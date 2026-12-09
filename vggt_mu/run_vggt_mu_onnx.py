"""Metric visual odometry with the VGGT-μ ONNX network in onnxruntime.

Frames go through the model (dynamic frame count and image size) in windows of N frames that share one frame
with the previous window. Each window's poses come from vggt-mu's averaging solver, scaled to metres
by the predicted scale, and are chained on the shared frame.

Writes a TUM trajectory (`frame_index tx ty tz qx qy qz qw`, camera-to-world, metres) and a JSON of the 3x3
intrinsics of each frame in the pixels of the original image.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from vggtmu.geometry import encoding_to_camera, mat_to_quat
from vggtmu.solver import solve

try:
    from .logging_utils import configure_logging, get_logger
except ImportError:
    from logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

DEFAULT_MODEL = Path(__file__).parent / "models" / "vggtmu.onnx"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def center_crop_resize(image_bgr: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(3, height, width) float32 RGB in [0, 1] of the center crop to the target aspect, and the 3x3 map from
    the pixels of that input to those of the original image."""
    orig_h, orig_w = image_bgr.shape[:2]
    crop_w, crop_h = (
        (round(orig_h * width / height), orig_h)
        if orig_w * height > width * orig_h
        else (orig_w, round(orig_w * height / width))
    )
    x0, y0 = (orig_w - crop_w) // 2, (orig_h - crop_h) // 2
    crop = cv2.cvtColor(image_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w], cv2.COLOR_BGR2RGB)
    interpolation = cv2.INTER_AREA if crop_w > width else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (width, height), interpolation=interpolation)
    scale = crop_w / width
    to_original = np.array([[scale, 0, x0], [0, scale, y0], [0, 0, 1]])
    return np.ascontiguousarray(resized.transpose(2, 0, 1), dtype=np.float32) / 255, to_original


def window_ids(num_frames: int, n: int) -> list[list[int]]:
    """Windows of n frames sharing one frame; the last one is moved back to end on the last frame."""
    windows = [list(range(start, start + n)) for start in range(0, num_frames - n + 1, n - 1)]
    if windows and windows[-1][-1] < num_frames - 1:
        windows.append(list(range(num_frames - n, num_frames)))
    return windows


class VGGTMuOnnx:
    def __init__(
        self, model_path: Path, num_frames: int, width: int, height: int, providers: list[str] | None = None
    ) -> None:
        available = ort.get_available_providers()
        providers = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(model_path), providers=providers)
        self.num_frames, self.width, self.height = num_frames, width, height
        self.output_names = [o.name for o in self.session.get_outputs()]
        logger.info(
            "Loaded %s with %s; windows of %d frames at %dx%d",
            model_path.name,
            self.session.get_providers(),
            num_frames,
            width,
            height,
        )

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3, H, W) images -> (N, 4, 4) camera-to-world poses in metres, first camera at the identity, and
        (N, 3, 3) intrinsics in the input's pixels."""
        values = self.session.run(None, {"images": images[None]})
        out = {name: torch.from_numpy(value) for name, value in zip(self.output_names, values)}
        extrinsics, intrinsics = encoding_to_camera(solve(out, "averaging"), images.shape[-2:])
        w2c = np.tile(np.eye(4), (len(images), 1, 1))
        w2c[:, :3, :4] = extrinsics[0].double().numpy()
        w2c[:, :3, 3] *= float(out["log_scale"].exp()[0])
        return np.linalg.inv(w2c), intrinsics[0].double().numpy()

    def run(self, image_paths: list[Path]) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Camera-to-world poses and original-pixel intrinsics of every frame, keyed by frame index."""
        if len(image_paths) < self.num_frames:
            raise ValueError(f"need at least {self.num_frames} frames, got {len(image_paths)}")
        poses_c2w, intrinsics, loaded = {}, {}, {}  # loaded: (image, to_original) of the current window only
        windows = window_ids(len(image_paths), self.num_frames)
        start = time.perf_counter()
        for ids in windows:
            loaded = {
                i: loaded.get(i) or center_crop_resize(cv2.imread(str(image_paths[i])), self.width, self.height)
                for i in ids
            }
            c2w, K = self.predict(np.stack([loaded[i][0] for i in ids]))
            anchor = max((k for k, i in enumerate(ids) if i in poses_c2w), default=None)
            world_from_window = np.eye(4) if anchor is None else poses_c2w[ids[anchor]] @ np.linalg.inv(c2w[anchor])
            for k, i in enumerate(ids):
                if i not in poses_c2w:
                    poses_c2w[i] = world_from_window @ c2w[k]
                    intrinsics[i] = loaded[i][1] @ K[k]
        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info(
            "%d frames in %d windows: %.1f ms/frame (image loading included)",
            len(image_paths),
            len(windows),
            elapsed_ms / len(image_paths),
        )
        return poses_c2w, intrinsics


def save_tum_trajectory(path: Path, poses_c2w: dict[int, np.ndarray]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for frame_id in sorted(poses_c2w):
            t = poses_c2w[frame_id][:3, 3]
            q = mat_to_quat(torch.from_numpy(poses_c2w[frame_id][:3, :3])).numpy()  # x, y, z, w
            f.write(f"{frame_id} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--frames", type=int, default=5, help="Frames per window")
    parser.add_argument("--width", type=int, default=256, help="Model input width, a multiple of 16")
    parser.add_argument("--height", type=int, default=144, help="Model input height, a multiple of 16")
    parser.add_argument("--step", type=int, default=1, help="Use every step-th image")
    parser.add_argument("--max-frames", type=int, help="Default: all")
    parser.add_argument("--providers", nargs="+", help="onnxruntime providers (default: CUDA if available, then CPU)")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu"))
    args = parser.parse_args()

    paths = sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)[:: args.step][
        : args.max_frames
    ]
    model = VGGTMuOnnx(args.model, args.frames, args.width, args.height, args.providers)
    poses_c2w, intrinsics = model.run(paths)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = args.output_dir / "trajectory_tum.txt"
    save_tum_trajectory(trajectory_path, poses_c2w)
    intrinsics_json = {paths[i].name: intrinsics[i].tolist() for i in sorted(intrinsics)}
    (args.output_dir / "intrinsics.json").write_text(json.dumps(intrinsics_json, indent=1))
    logger.info("Wrote %s and intrinsics.json", trajectory_path)


if __name__ == "__main__":
    configure_logging()
    main()
