"""Run DA3-only VO (SequentialDA3VO) on one image sequence with one DA3 model.

    python da3_vo/run_vo.py --model da3_base_5 --backend triton --triton-url localhost:8001 \
        --colmap-root /path/to/session --colmap-prefix front/ --output-dir output_da3_vo

Writes trajectory.txt (TUM, camera-to-world), trajectory.png, and metrics.json when reference poses exist.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from .cli_common import add_backend_args, add_sequence_args, load_sequences, make_backend
    from .logging_utils import configure_logging, get_logger
    from .metrics import align_trajectory, trajectory_metrics, window_metrics
    from .models import DEFAULT_MODEL, get_model_spec, list_model_names
    from .trajectory_io import plot_trajectories, save_tum_trajectory
    from .vo_base import SequentialDA3VO
except ImportError:
    from cli_common import add_backend_args, add_sequence_args, load_sequences, make_backend
    from logging_utils import configure_logging, get_logger
    from metrics import align_trajectory, trajectory_metrics, window_metrics
    from models import DEFAULT_MODEL, get_model_spec, list_model_names
    from trajectory_io import plot_trajectories, save_tum_trajectory
    from vo_base import SequentialDA3VO


logger = get_logger(__name__)


def run_sequence(vo: SequentialDA3VO, image_paths, log_every: int = 50):
    start = time.perf_counter()
    for idx, path in enumerate(image_paths):
        image = cv2.imread(path)
        if image is None:
            raise FileNotFoundError(path)
        result = vo.process_image(image)
        if result.window_ran and (result.window_id % max(1, log_every // vo.stride) == 0):
            logger.info(
                "frame %d/%d window %d %s %.1fms",
                idx + 1,
                len(image_paths),
                result.window_id,
                result.window_frame_ids,
                result.latency_ms,
            )
    vo.finish()
    return time.perf_counter() - start


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=list_model_names())
    parser.add_argument("--overlap", type=int, default=1, help="Frames shared between consecutive windows")
    parser.add_argument("--output-dir", default="output_da3_vo")
    add_backend_args(parser)
    add_sequence_args(parser)
    args = parser.parse_args()

    spec = get_model_spec(args.model)
    sequence = load_sequences(args)[0]
    out_dir = Path(args.output_dir) / f"{sequence.name}_{spec.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("%s: %d frames with %s", sequence.name, len(sequence), spec.name)

    with make_backend(args, spec) as backend:
        vo = SequentialDA3VO(backend, overlap=args.overlap)
        wall_s = run_sequence(vo, sequence.image_paths)

    traj = vo.trajectory_c2w()
    save_tum_trajectory(out_dir / "trajectory.txt", traj)
    latencies = np.asarray(vo.window_latencies_ms)
    summary = {
        "model": spec.name,
        "sequence": sequence.name,
        "num_frames": len(sequence),
        "num_posed": len(traj),
        "num_windows": len(vo.windows),
        "window_latency_ms_mean": float(latencies.mean()) if latencies.size else None,
        "wall_time_s": wall_s,
    }

    if sequence.ref_c2w:
        tm = trajectory_metrics(traj, sequence.ref_c2w)
        wins = [(w.frame_ids, w.local_c2w) for w in vo.windows]
        wm = window_metrics(wins, sequence.ref_c2w, pairs="adjacent")
        wm_first = window_metrics(wins, sequence.ref_c2w, pairs="first")
        summary["trajectory"] = tm.to_dict() if tm else None
        summary["window"] = wm.to_dict() if wm else None
        summary["window_from_first"] = wm_first.to_dict() if wm_first else None
        plot_trajectories(
            out_dir / "trajectory.png",
            {spec.name: align_trajectory(traj, sequence.ref_c2w)},
            reference=sequence.ref_c2w,
            title=f"{sequence.name} ({spec.name}, Sim3-aligned)",
        )
    else:
        plot_trajectories(out_dir / "trajectory.png", {spec.name: traj}, title=f"{sequence.name} ({spec.name})")

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results in %s:\n%s", out_dir, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
