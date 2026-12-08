"""Export a DA3 model in MODEL_SPECS to ONNX at its frame count and input size (e.g. da3_small_5_448x252).

Needs a CUDA GPU and the official Depth-Anything-3 code at the commit the shipped models were exported from, with
the two export patches from https://huggingface.co/gggliuye/Depth-Anything-V3-ONNX:

    git clone https://github.com/ByteDance-Seed/Depth-Anything-3 && cd Depth-Anything-3
    git checkout 41736238f5bced4debf3f2a12375d2466874866d
    git apply da3_diff_1.patch da3_diff_2.patch && pip install -e .

    python da3_vo/scripts/export_onnx.py --model da3_small_5_448x252 --image-dir /data/seq/images/front

Weights come from Hugging Face (depth-anything/DA3-SMALL or DA3-BASE), unchanged. The graph matches the shipped
exports: CUDA FP16 autocast, opset 20, outputs depth, intrinsics, extrinsics (w2c, 3x4), depth_conf. Exporting
da3_small_5 this way reproduces the shipped da3_small_5_504x280.onnx bit for bit. With --image-dir, the ONNX
outputs are compared with PyTorch on 5 real frames.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python da3_vo/<dir>/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import get_model_spec, list_model_names

logger = get_logger(__name__)

OUTPUT_NAMES = ["depth", "intrinsics", "extrinsics", "depth_conf"]


def build_wrapper(variant: str):
    import torch
    from depth_anything_3.api import DepthAnything3

    class DA3Export(torch.nn.Module):
        def __init__(self, api):
            super().__init__()
            self.api = api

        def forward(self, image):
            with torch.no_grad(), torch.autocast(device_type=image.device.type, dtype=torch.float16):
                out = self.api.model(
                    image, extrinsics=None, intrinsics=None, export_feat_layers=[], infer_gs=False, use_ray_pose=False
                )
            return out["depth"], out["intrinsics"], out["extrinsics"][..., :3, :], out["depth_conf"]

    api = DepthAnything3.from_pretrained(f"depth-anything/DA3-{variant.upper()}")
    return DA3Export(api).cuda().eval()


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help=f"one of {list_model_names()}")
    parser.add_argument("--output", default=None, help="default: the model's onnx_path()")
    parser.add_argument("--image-dir", default=None, help="compare ONNX and PyTorch outputs on 5 of these frames")
    args = parser.parse_args()

    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    import torch

    spec = get_model_spec(args.model)
    output = Path(args.output) if args.output else spec.onnx_path()
    output.parent.mkdir(parents=True, exist_ok=True)

    model = build_wrapper(spec.variant)
    dummy = torch.zeros(1, spec.num_frames, 3, spec.input_height, spec.input_width, device="cuda")
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(output),
            export_params=True,
            do_constant_folding=True,
            opset_version=20,
            input_names=["image"],
            output_names=OUTPUT_NAMES,
            training=torch.onnx.TrainingMode.EVAL,
        )
    logger.info("wrote %s", output)

    if args.image_dir:
        import onnxruntime as ort

        paths = sorted(
            glob.glob(os.path.join(args.image_dir, "*.jpg")) + glob.glob(os.path.join(args.image_dir, "*.png"))
        )
        frames = [center_crop_resize(cv2.imread(p), spec.input_width, spec.input_height)[0] for p in paths[0:40:8]]
        image = np.stack(frames[: spec.num_frames])[None]
        with torch.no_grad():
            expected = [t.float().cpu().numpy() for t in model(torch.from_numpy(image).cuda())]
        session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
        for name, reference, got in zip(OUTPUT_NAMES, expected, session.run(OUTPUT_NAMES, {"image": image})):
            relative = np.abs(got - reference) / (np.abs(reference) + 1e-6)
            logger.info(
                "%s %s: max abs diff %.3g, median rel diff %.3g",
                name,
                got.shape,
                np.abs(got - reference).max(),
                np.median(relative),
            )


if __name__ == "__main__":
    main()
