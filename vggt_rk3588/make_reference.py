"""Save one window of real frames, as the RKNN model takes them (export_static_onnx.stack_frames), and the outputs
of the dynamic-shape ONNX without conditioning in onnxruntime (CPU, fp32) to an npz, for benchmark_npu.py to check
the NPU outputs against."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_static_onnx import stack_frames  # noqa: E402
from run_vggt_mu_onnx import DEFAULT_MODEL, IMAGE_SUFFIXES, VGGTMuOnnx, center_crop_resize  # noqa: E402

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", type=Path, default=Path("data/vggt_mu_front_640x544/VID_20260904_153909/images"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--start", type=int, default=100, help="Index of the window's first image")
    parser.add_argument("--output", type=Path, help="Default: output/vggt_rk3588/reference_n<N>_<H>x<W>.npz")
    args = parser.parse_args()
    output = args.output or Path(f"output/vggt_rk3588/reference_n{args.frames}_{args.height}x{args.width}.npz")

    paths = sorted(path for path in args.image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    paths = paths[args.start : args.start + args.frames]
    images = np.stack([center_crop_resize(cv2.imread(str(path)), args.width, args.height)[0] for path in paths])
    network = VGGTMuOnnx(args.model, args.width, args.height, providers=["CPUExecutionProvider"])
    outputs = network.predict(images)[2]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output,
        **{"input/images": stack_frames(images)},
        **{f"output/{name}": value for name, value in outputs.items()},
    )
    logger.info("Wrote %s from %s .. %s", output, paths[0].name, paths[-1].name)


if __name__ == "__main__":
    configure_logging()
    main()
