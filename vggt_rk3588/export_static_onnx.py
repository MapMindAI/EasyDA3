"""Export VGGT-μ to ONNX at one fixed frame count and image size for the RKNN converter.

The RKNN toolkit needs static shapes and no control flow. Tracing at a fixed shape with the rope sizes as Python
ints leaves only the If nodes of `tile` and `squeeze(-1)`; their conditions are evaluated once at that shape and
replaced by the branch taken, then onnxsim folds the shape arithmetic.

DINOv3's residual stream reaches about 8.5e4 on a few channels, past the fp16 maximum (65504), so the NPU's fp16
gives inf and then NaN. The residual stream is scaled by --encoder-residual-scale (patch embedding, class and storage
tokens, layer scales) with the LayerNorm eps scaled by its square: every LayerNorm output, and so the network's
outputs, stay the same in exact arithmetic.

Encoder block 0's attention scores reach about 7e5 (every other attention layer stays below 1e4). The block's attention
is exported overflow-safe: the scores divided by --block0-score-divisor, minus their row maximum, times the divisor,
then the softmax: exact, as softmax ignores a row shift and scores far below the maximum give 0 either way.

The model's only input is `images`: the conditioning is fixed to none (VO), as constants. Six inputs of shapes
(1, N, 9), (1, N) and (1,) gave inputs-dependent wrong outputs on the board even when they could not affect the result.
The images are one (1, 3, N * H, W) input, the frames stacked top to bottom: rknn-toolkit-lite2 corrupts inputs whose
first (batch) dimension is above 1 (airockchip/rknn-toolkit2#584; here (N, 3, H, W) was permuted in place on every
call). The mean and std normalization is folded into the patch embedding (a 16x16 stride-16 convolution without
padding, so exactly).
"""

import argparse
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import onnx
import onnxruntime as ort
import onnxsim
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_onnx import OUTPUT_NAMES, VGGTMuNetwork  # noqa: E402
from run_vggt_mu_onnx import conditioning_inputs  # noqa: E402
from vggtmu import VGGTMu  # noqa: E402
from vggtmu.conditioning import Conditioning  # noqa: E402
from vggtmu.dinov3 import DINOv3  # noqa: E402
from vggtmu.layers import RopeEmbedding  # noqa: E402

logger = get_logger(__name__)


def inline_static_ifs(model: onnx.ModelProto, feeds: dict[str, np.ndarray]) -> onnx.ModelProto:
    """Replace each If node by the branch its condition takes for these inputs."""
    graph = model.graph
    conditions = [node.input[0] for node in graph.node if node.op_type == "If"]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    probe.graph.output.extend(onnx.helper.make_empty_tensor_value_info(name) for name in conditions)
    session = ort.InferenceSession(probe.SerializeToString(), providers=["CPUExecutionProvider"])
    taken = dict(zip(conditions, session.run(conditions, feeds)))
    nodes = []
    for node in graph.node:
        if node.op_type != "If":
            nodes.append(node)
            continue
        branch_name = "then_branch" if taken[node.input[0]] else "else_branch"
        branch = next(attribute.g for attribute in node.attribute if attribute.name == branch_name)
        nodes.extend(branch.node)
        nodes.extend(
            onnx.helper.make_node("Identity", [branch_output.name], [output])
            for branch_output, output in zip(branch.output, node.output)
        )
    del graph.node[:]
    graph.node.extend(nodes)
    return model


def drop_frame_round_trip(model: onnx.ModelProto) -> None:
    """Drop the Unsqueeze and Reshape that take the (N, 3, H, W) frames to 5-D and back before the first Conv."""
    unsqueeze = next(node for node in model.graph.node if node.op_type == "Unsqueeze")
    reshape = next(node for node in model.graph.node if unsqueeze.output[0] in node.input)
    if reshape.op_type != "Reshape" or "Conv" not in {
        consumer.op_type for consumer in model.graph.node if reshape.output[0] in consumer.input
    }:
        raise RuntimeError(f"unexpected image path after {unsqueeze.name}")
    frames = unsqueeze.input[0]
    for node in model.graph.node:
        node.input[:] = [frames if name == reshape.output[0] else name for name in node.input]
    model.graph.node.remove(unsqueeze)
    model.graph.node.remove(reshape)
    used = {name for node in model.graph.node for name in node.input}
    for initializer in [tensor for tensor in model.graph.initializer if tensor.name not in used]:
        model.graph.initializer.remove(initializer)


@torch.no_grad()
def scale_encoder_residual(encoder: DINOv3, scale: float) -> None:
    """Multiply the encoder's residual stream by scale without changing its normalized output."""
    for parameter in (
        encoder.patch_embed.proj.weight,
        encoder.patch_embed.proj.bias,
        encoder.cls_token,
        encoder.storage_tokens,
        *(gamma for block in encoder.blocks for gamma in (block.ls1.gamma, block.ls2.gamma)),
    ):
        parameter.mul_(scale)
    for norm in (encoder.norm, *(norm for block in encoder.blocks for norm in (block.norm1, block.norm2))):
        norm.eps *= scale**2


@torch.no_grad()
def fold_normalization_into_patch_embed(model: VGGTMu) -> None:
    """Make the patch embedding take [0, 1] images: conv(W, (x - mean) / std) = conv(W / std, x) - sum(W mean / std)."""
    projection = model.encoder.patch_embed.proj
    mean, std = model.mean.view(1, 3, 1, 1), model.std.view(1, 3, 1, 1)
    projection.bias -= (projection.weight * mean / std).sum(dim=(1, 2, 3))
    projection.weight /= std
    model.mean.zero_()
    model.std.fill_(1)


def overflow_safe_attention(attention: torch.nn.Module, divisor: float):
    """A forward for a vggtmu Attention whose scores stay within fp16 range up to divisor * 65504."""

    def forward(x, rope=None):
        B, N, C = x.shape
        q, k, v = attention.heads(x, rope)
        scores = (q / (divisor * q.shape[-1] ** 0.5)) @ k.transpose(-1, -2)
        scores = (scores - scores.amax(dim=-1, keepdim=True)) * divisor
        return attention.proj((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, N, C))

    return forward


def stack_frames(images: np.ndarray) -> np.ndarray:
    """(N, 3, H, W) frames -> the (1, 3, N * H, W) model input."""
    return np.ascontiguousarray(images.transpose(1, 0, 2, 3).reshape(1, 3, -1, images.shape[-1]))


class UnconditionedNetwork(torch.nn.Module):
    """VGGTMuNetwork on stacked frames (stack_frames) and no conditioning."""

    def __init__(self, network: VGGTMuNetwork, frames: int) -> None:
        super().__init__()
        self.network = network
        self.frames = frames
        self.conditioning = [
            torch.from_numpy(value) for value in conditioning_inputs(Conditioning.empty(1, frames)).values()
        ]

    def forward(self, images):
        frames = images.reshape(3, self.frames, -1, images.shape[-1]).transpose(0, 1)
        return self.network(frames[None], *self.conditioning)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument(
        "--encoder-residual-scale", type=float, default=0.125, help="Keeps the encoder within fp16 range; 1 disables"
    )
    parser.add_argument("--block0-score-divisor", type=float, default=64.0)
    parser.add_argument("--output", type=Path, help="Default: output/vggt_rk3588/vggtmu_n<N>_<H>x<W>.onnx")
    args = parser.parse_args()
    output = args.output or Path(f"output/vggt_rk3588/vggtmu_n{args.frames}_{args.height}x{args.width}.onnx")
    output.parent.mkdir(parents=True, exist_ok=True)

    network = VGGTMuNetwork(VGGTMu.from_pretrained().float()).eval()
    scale_encoder_residual(network.model.encoder, args.encoder_residual_scale)
    fold_normalization_into_patch_embed(network.model)
    block0_attention = network.model.encoder.blocks[0].attn
    block0_attention.forward = overflow_safe_attention(block0_attention, args.block0_score_divisor)
    images = stack_frames(np.random.rand(args.frames, 3, args.height, args.width).astype(np.float32))
    original_rope_forward = RopeEmbedding.forward

    def static_rope(self, H, W):
        return original_rope_forward(self, int(H), int(W))

    with torch.no_grad(), mock.patch.object(RopeEmbedding, "forward", static_rope):
        torch.onnx.export(
            UnconditionedNetwork(network, args.frames),
            (torch.from_numpy(images),),
            str(output),
            input_names=["images"],
            output_names=OUTPUT_NAMES,
            opset_version=17,
            dynamo=False,
        )
    model, ok = onnxsim.simplify(inline_static_ifs(onnx.load(str(output)), {"images": images}))
    if not ok:
        raise RuntimeError("onnxsim check failed")
    drop_frame_round_trip(model)
    onnx.save(model, str(output))
    logger.info("Wrote %s (%d nodes)", output, len(model.graph.node))


if __name__ == "__main__":
    configure_logging()
    main()
