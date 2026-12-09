"""Rewrite a DA3 ONNX export into an opset-11 ONNX that compiles for the RDK X5 BPU.

    python rdk/prepare_onnx.py --model da3_small_5 --reference-view 0 \
        --image-dir /data/seq/images/front --output output/da3_rdk/da3_small_5_bpu.onnx

With --image-dir it compares the outputs of the original and the rewritten model on N real frames.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python rdk/prepare_onnx.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.evaluation.datasets import load_image_folder
from da3_vo.evaluation.metrics import rotation_angle_deg
from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import DEFAULT_ONNX_DIR, get_model_spec, list_model_names
from rdk import onnx_rewrite

logger = get_logger(__name__)

# ops hb_mapper places on the CPU when they remain
CPU_OPS = ("ArgMin", "Where", "ScatterND", "ScatterElements", "Gather", "Neg", "Erf", "Flatten", "Softmax")


def prepare(model, reference_view: int):
    import onnxslim

    onnx_rewrite.fix_reference_view(model, reference_view)
    model = onnxslim.slim(model)  # folds Shape / Einsum / RoPE tables and the now-constant frame reordering
    counts = {
        "QKV splits": onnx_rewrite.split_qkv(model),
        "Neg -> Mul": onnx_rewrite.neg_to_mul(model),
        "identity frame permutations": onnx_rewrite.remove_identity_permutations(model),
        "token-0 ScatterND -> Concat": onnx_rewrite.token0_scatter_to_concat(model),
    }
    onnx_rewrite.input_to_4d(model)
    model = onnxslim.slim(model)
    counts["FP16 casts"] = onnx_rewrite.to_fp32(model)
    counts["LayerNorm"] = onnx_rewrite.decompose_layernorm(model)
    counts["GELU"] = onnx_rewrite.decompose_gelu(model)
    counts["attention splits"] = onnx_rewrite.split_attention_probabilities(model)
    logger.info("rewrites: %s", counts)
    unmatched = [name for name, count in counts.items() if count == 0]
    if unmatched:
        raise RuntimeError(f"rewrites matched nothing (export or onnxslim output changed?): {unmatched}")
    onnx_rewrite.downgrade_to_opset11(model)
    return model


def load_frames(image_dir: str, spec, step: int) -> np.ndarray:
    paths = load_image_folder(image_dir, step=step, max_frames=spec.num_frames).image_paths
    frames = [center_crop_resize(cv2.imread(p), spec.input_width, spec.input_height)[0] for p in paths]
    return np.stack(frames)[None]


def run_onnxruntime(path: str, frames: np.ndarray) -> dict:
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.log_severity_level = 3
    session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    model_input = session.get_inputs()[0]
    outputs = session.run(None, {model_input.name: frames.reshape(model_input.shape)})
    return dict(zip([o.name for o in session.get_outputs()], outputs))


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="da3_small_5", help=f"one of {list_model_names()}")
    parser.add_argument("--reference-view", type=int, default=0, help="frame index used as DA3's reference view")
    parser.add_argument("--image-dir", default=None, help="frames to compare original and rewritten outputs")
    parser.add_argument("--step", type=int, default=2, help="frame step for --image-dir")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import onnx

    spec = get_model_spec(args.model)
    source = str(spec.onnx_path(DEFAULT_ONNX_DIR))
    model = onnx.shape_inference.infer_shapes(prepare(onnx.load(source), args.reference_view))
    onnx.checker.check_model(model)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output))
    ops = collections.Counter(node.op_type for node in model.graph.node)
    dims = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    logger.info("wrote %s: input %s, %d nodes", output, dims, len(model.graph.node))
    logger.info("ops that may run on the CPU: %s", {op: ops[op] for op in CPU_OPS if ops[op]})

    if args.image_dir:
        frames = load_frames(args.image_dir, spec, args.step)
        original = run_onnxruntime(source, frames)
        rewritten = run_onnxruntime(str(output), frames)
        depth = np.median(np.abs(rewritten["depth"] - original["depth"]) / np.abs(original["depth"]))
        rotation = max(
            rotation_angle_deg(a[:3, :3] @ b[:3, :3].T)
            for a, b in zip(rewritten["extrinsics"][0], original["extrinsics"][0])
        )
        focal = np.abs(rewritten["intrinsics"][0][:, 0, 0] / original["intrinsics"][0][:, 0, 0] - 1).max()
        logger.info(
            "vs original: depth median relative diff %.4f, rotation max diff %.3f deg, focal max relative diff %.4f",
            depth,
            rotation,
            focal,
        )


if __name__ == "__main__":
    main()
