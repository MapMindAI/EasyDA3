"""Compare the poses vggt-mu's solver gets from the NPU outputs (benchmark_npu.py --save-outputs) with those from the
onnxruntime reference (make_reference.py): relative pose of each frame to the first, focal lengths and metric scale."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from vggtmu.benchmarks.metrics import rotation_error
from vggtmu.conditioning import Conditioning

repo_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo_root), str(repo_root / "vggt_mu")]
from common.logging_utils import configure_logging, get_logger  # noqa: E402
from export_onnx import OUTPUT_NAMES  # noqa: E402
from run_vggt_mu_onnx import solve_window  # noqa: E402

logger = get_logger(__name__)


def solve_poses(outputs: dict[str, np.ndarray], image_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """(N, 4, 4) camera-to-world poses in metres relative to the first frame, (N,) focal lengths in pixels, scale."""
    network_outputs = {name: torch.from_numpy(outputs[name].astype(np.float32)) for name in OUTPUT_NAMES}
    frames = network_outputs["pose_enc"].shape[1]
    poses_c2w, intrinsics = solve_window(network_outputs, image_hw, Conditioning.empty(1, frames))
    scale = float(network_outputs["log_scale"].exp()[0])
    return np.linalg.inv(poses_c2w[0]) @ poses_c2w, intrinsics[:, 0, 0], scale


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("npu_outputs", type=Path)
    args = parser.parse_args()

    reference = np.load(args.reference)
    npu = np.load(args.npu_outputs)
    expected = {name: reference[f"output/{name}"] for name in OUTPUT_NAMES}
    frames = expected["pose_enc"].shape[1]
    stacked_height, width = reference["input/images"].shape[-2:]
    image_hw = (stacked_height // frames, width)
    reference_c2w, reference_focal, reference_scale = solve_poses(expected, image_hw)
    npu_c2w, npu_focal, npu_scale = solve_poses({name: npu[name] for name in OUTPUT_NAMES}, image_hw)
    logger.info("scale: NPU %.3f, reference %.3f", npu_scale, reference_scale)
    logger.info("focal (px): NPU %s, reference %s", npu_focal.round(1), reference_focal.round(1))
    for frame in range(1, frames):
        logger.info(
            "frame %d: reference travel %.3f m, rotation %.2f deg; NPU vs reference: %.4f m, %.3f deg",
            frame,
            np.linalg.norm(reference_c2w[frame, :3, 3]),
            rotation_error(np.eye(3), reference_c2w[frame, :3, :3]),
            np.linalg.norm(npu_c2w[frame, :3, 3] - reference_c2w[frame, :3, 3]),
            rotation_error(reference_c2w[frame, :3, :3], npu_c2w[frame, :3, :3]),
        )


if __name__ == "__main__":
    configure_logging()
    main()
