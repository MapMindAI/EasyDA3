"""Export the VGGT-μ network (encoder, looped trunk, heads) to one ONNX file with a dynamic frame count and image size.

The pose solver (vggtmu.solver.solve) stays outside the graph: the ONNX outputs are exactly what
VGGTMu.forward returns, so VGGTMu.predict's post-processing applies unchanged. The optional conditioning on known
poses and focal lengths (vggtmu.conditioning.Conditioning) enters as its tensors: `cond_enc`, `pose_mask`,
`fov_mask` and `scale_known` (0/1 floats) and `cond_log_scale` (the log of `Conditioning.scale`); all zeros means
no conditioning.
The relative head runs on all N x N pairs at once instead of the off-diagonal ones in chunks; the
diagonal is set to the values the original leaves there (identity pose, zero information and confidence).
"""

import argparse
import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from vggtmu import VGGTMu
from vggtmu.conditioning import Conditioning, build_conditioning
from vggtmu.dinov3 import DINOv3
from vggtmu.layers import RopeEmbedding

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

try:
    from .run_vggt_mu_onnx import conditioning_inputs
except ImportError:
    from run_vggt_mu_onnx import conditioning_inputs

logger = get_logger(__name__)

INPUT_NAMES = ["images", "cond_enc", "pose_mask", "fov_mask", "cond_log_scale", "scale_known"]
OUTPUT_NAMES = ["pose_enc", "rel_pose_enc", "rel_l_params", "rel_conf", "log_scale"]
CHECK_SHAPES = [(5, 256, 256), (10, 144, 256), (3, 192, 256), (16, 144, 256), (5, 256, 144)]  # (N, H, W)


# Copies of the upstream forwards for the export only: upstream's Python max(H, W) and len(x) on shapes would be
# frozen to the export shape by tracing. Otherwise unchanged (DINOv3: no gradient checkpointing).
def rope_forward(self, H, W):
    kw = dict(device=self.periods.device, dtype=torch.float32)
    s = torch.maximum(torch.as_tensor(H), torch.as_tensor(W)).float()
    coords = torch.stack(
        torch.meshgrid(torch.arange(0.5, H, **kw) / s, torch.arange(0.5, W, **kw) / s, indexing="ij"), -1
    )
    angles = 2 * math.pi * (2 * coords.flatten(0, 1) - 1)[:, :, None] / self.periods
    angles = angles.flatten(1, 2).tile(2)
    return angles.sin(), angles.cos()


def dinov3_forward(self, x, cls=False):
    H, W = x.shape[-2] // 16, x.shape[-1] // 16
    x = self.patch_embed(x)
    prefix = torch.cat([self.cls_token, self.storage_tokens], dim=1).expand(x.shape[0], -1, -1)
    x = torch.cat([prefix, x], dim=1)
    rope = self.rope_embed(H, W)
    for block in self.blocks:
        x = block(x, rope)
    x = self.norm(x)
    return (x[:, prefix.shape[1] :], x[:, 0]) if cls else x[:, prefix.shape[1] :]


class VGGTMuNetwork(nn.Module):
    def __init__(self, model: VGGTMu) -> None:
        super().__init__()
        self.model = model

    def forward(self, images, cond_enc, pose_mask, fov_mask, cond_log_scale, scale_known):
        m = self.model
        B, N = images.shape[:2]
        c = m.conditioner  # PoseConditioner.forward on the Conditioning tensors
        pose, fov = pose_mask[..., None], fov_mask[..., None]
        scale = (scale_known[:, None] * pose_mask)[..., None]
        log_scale = cond_log_scale[:, None, None].expand(B, N, 1)
        cond_embed = c.gate * (
            pose * (c.pose(cond_enc[..., :7]) + c.markers[0])
            + fov * (c.fov(cond_enc[..., 7:9]) + c.markers[1])
            + scale * (c.scale(log_scale) + c.markers[2])
        )
        feats = m.trunk(images, cond_embed, m.cfg.steps)
        pose_enc, feat = m.camera_head(feats[-1], m.num_special)
        head = m.rel_head
        C = feat.shape[-1]
        pairs = torch.cat([feat[:, :, None].expand(B, N, N, C), feat[:, None].expand(B, N, N, C)], dim=-1)
        x = head.rel_backbone(pairs)
        frame = torch.arange(N, device=images.device)
        eye = (frame[:, None] == frame[None]).float()
        off_diag = (1 - eye)[None, :, :, None]
        identity_q = eye[None, :, :, None] * images.new_tensor([0.0, 0.0, 0.0, 1.0])
        t = head.fc_rel_t(x) * off_diag
        q = head.fc_rel_qvec(x) * off_diag + identity_q
        fov = pose_enc[:, None, :, 7:9].expand(B, N, N, 2)
        rel_pose_enc = torch.cat([t, q, fov], dim=-1)
        rel_l_params = head.fc_rel_l_params(x) * off_diag
        rel_conf = head.fc_rel_conf(x).squeeze(-1) * off_diag[..., 0]
        return pose_enc, rel_pose_enc, rel_l_params, rel_conf, m.scale_head(feat)


def random_conditioning(n: int, h: int, w: int) -> Conditioning:
    """Known poses and focal lengths on all frames but the last, in metres."""
    poses = torch.eye(4).repeat(1, n, 1, 1)
    poses[..., :3, 3] = torch.randn(1, n, 3)
    K = torch.tensor([[0.8 * w, 0, w / 2], [0, 0.8 * w, h / 2], [0, 0, 1]]).repeat(1, n, 1, 1)
    known = torch.arange(n)[None] < n - 1
    return build_conditioning(poses, K, (h, w), known, known, torch.tensor([True]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "models" / "vggtmu.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model = VGGTMu.from_pretrained().float()
    network = VGGTMuNetwork(model).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pairs = {1: "frames", 2: "frames"}
    frames = {1: "frames"}
    dynamic_axes = {
        "images": {1: "frames", 3: "height", 4: "width"},
        **{name: frames for name in ("cond_enc", "pose_mask", "fov_mask")},
        "pose_enc": {1: "frames"},
        **{name: pairs for name in ("rel_pose_enc", "rel_l_params", "rel_conf")},
    }
    patches = (
        mock.patch.object(RopeEmbedding, "forward", rope_forward),
        mock.patch.object(DINOv3, "forward", dinov3_forward),
    )
    # Traced at a shape unlike any check shape, so a size frozen into the graph fails the check below.
    with torch.no_grad(), patches[0], patches[1]:
        torch.onnx.export(
            network,
            (
                torch.rand(1, 4, 3, 160, 224),
                *map(torch.from_numpy, conditioning_inputs(random_conditioning(4, 160, 224)).values()),
            ),
            str(args.output),
            input_names=INPUT_NAMES,
            output_names=OUTPUT_NAMES,
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
        )
    logger.info("Wrote %s (%.0f MiB)", args.output, args.output.stat().st_size / 2**20)

    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    for (n, h, w), conditioned in [(shape, False) for shape in CHECK_SHAPES] + [(CHECK_SHAPES[0], True)]:
        images = torch.rand(1, n, 3, h, w)
        cond = random_conditioning(n, h, w) if conditioned else Conditioning.empty(1, n)
        with torch.no_grad():
            reference = model(images, cond)  # upstream code, CPU: no autocast, fp32
        inputs = {"images": images.numpy(), **conditioning_inputs(cond)}
        outputs = dict(zip(OUTPUT_NAMES, session.run(None, inputs)))
        relative = {
            k: np.abs(outputs[k] - reference[k].numpy()).max() / max(np.abs(reference[k].numpy()).max(), 1e-6)
            for k in OUTPUT_NAMES
        }
        worst = max(relative, key=relative.get)
        logger.info(
            "%2d frames %dx%d%s: max diff vs PyTorch %.1e of max |%s|",
            n,
            w,
            h,
            " conditioned" if conditioned else "",
            relative[worst],
            worst,
        )


if __name__ == "__main__":
    configure_logging()
    main()
