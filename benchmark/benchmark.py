"""Benchmark every DA3 model variant on DA3-only VO.

For each model and each sequence it runs SequentialDA3VO and records:
  - speed: per-window inference latency (after warm-up) and inference time per input frame;
  - accuracy vs. reference poses (COLMAP sequences only):
      * window metrics: scale-free relative rotation / translation-direction error of DA3 poses inside each
        window (model quality, independent of chaining),
      * trajectory metrics: ATE RMSE after Sim(3) alignment and per-step RPE of the chained trajectory,
      * depth at the COLMAP sparse points (per-frame median scale) and focal length error.

    python benchmark/benchmark.py --backend triton --triton-url localhost:8001 \
        --colmap-root /data/session_a --colmap-root /data/session_b --colmap-prefix front/ \
        --models all --output-dir output_da3_vo_benchmark

Writes <output-dir>/results.json, results.md, and per-sequence trajectories / plots.
"""

from __future__ import annotations

import argparse
import sys
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python benchmark/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.evaluation.metrics import (
    align_trajectory,
    depth_metrics,
    focal_error_percent,
    trajectory_metrics,
    window_metrics,
)
from da3_vo.evaluation.trajectory_io import plot_trajectories, save_tum_trajectory
from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import get_model_spec, list_model_names
from da3_vo.scripts.cli_common import add_backend_args, add_sequence_args, load_sequences, make_backend
from da3_vo.scripts.run_vo import run_sequence
from da3_vo.vo.sequential import SequentialDA3VO


logger = get_logger(__name__)


def gpu_memory_used_mb() -> Optional[int]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def warm_up(backend, image_paths: List[str], repeats: int) -> None:
    spec = backend.spec
    frames = []
    for path in image_paths[: spec.num_frames]:
        tensor, _ = center_crop_resize(cv2.imread(path), spec.input_width, spec.input_height)
        frames.append(tensor)
    while len(frames) < spec.num_frames:
        frames.append(frames[-1])
    for _ in range(repeats):
        backend.infer(frames)


def benchmark_model(args, model_name: str, sequences, out_dir: Path) -> List[dict]:
    spec = get_model_spec(model_name)
    overlap = min(args.overlap, spec.num_frames - 1)
    rows = []

    with make_backend(args, spec) as backend:
        warm_up(backend, sequences[0].image_paths, args.warmup)
        gpu_mb = gpu_memory_used_mb()

        for sequence in sequences:
            logger.info("[%s] %s: %d frames, overlap %d", spec.name, sequence.name, len(sequence), overlap)
            vo = SequentialDA3VO(backend, overlap=overlap, keep_depth=bool(sequence.ref_sparse_depth))
            wall_s = run_sequence(vo, sequence.image_paths)

            traj = vo.trajectory_c2w()
            lat = np.asarray(vo.window_latencies_ms)
            row = {
                "model": spec.name,
                "variant": spec.variant,
                "num_frames_per_window": spec.num_frames,
                "overlap": overlap,
                "sequence": sequence.name,
                "num_frames": len(sequence),
                "num_posed": len(traj),
                "num_windows": len(vo.windows),
                "latency_ms_mean": float(lat.mean()),
                "latency_ms_median": float(np.median(lat)),
                "latency_ms_p90": float(np.percentile(lat, 90)),
                "infer_ms_per_frame": float(lat.sum() / max(1, len(sequence))),
                "wall_time_s": float(wall_s),
                "gpu_memory_used_mb": gpu_mb,
            }

            if sequence.ref_c2w:
                tm = trajectory_metrics(traj, sequence.ref_c2w)
                wins = [(w.frame_ids, w.local_c2w) for w in vo.windows]
                wm = window_metrics(wins, sequence.ref_c2w, pairs="adjacent")
                wm_first = window_metrics(wins, sequence.ref_c2w, pairs="first")
                row["trajectory"] = tm.to_dict() if tm else None
                row["window"] = wm.to_dict() if wm else None
                row["window_from_first"] = wm_first.to_dict() if wm_first else None
                row["_aligned"] = align_trajectory(traj, sequence.ref_c2w)
                frames = [(i, f) for i, f in vo.frames.items() if f.pose_c2w is not None]
                dm = depth_metrics(
                    [
                        (f.depth, f.crop, sequence.ref_sparse_depth[i])
                        for i, f in frames
                        if i in sequence.ref_sparse_depth
                    ]
                )
                row["depth"] = dm.to_dict() if dm else None
                row["focal_err_percent"] = focal_error_percent(
                    [(f.intrinsics_original, sequence.ref_K[i]) for i, f in frames if i in sequence.ref_K]
                )
            else:
                row["_aligned"] = traj

            save_tum_trajectory(out_dir / sequence.name / f"{spec.name}.txt", traj)
            rows.append(row)
            logger.info(
                "[%s] %s: %.1fms/window, ATE %s",
                spec.name,
                sequence.name,
                row["latency_ms_mean"],
                f"{row['trajectory']['ate_rmse_percent']:.2f}%" if row.get("trajectory") else "n/a",
            )
    return rows


def _fmt(value, fmt="{:.2f}") -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "-"
    return fmt.format(value)


def write_markdown(path: Path, rows: List[dict], args) -> None:
    lines = [
        "# DA3 VO model benchmark",
        "",
        f"- backend: `{args.backend}`" + (f" (`{args.triton_url}`)" if args.backend == "triton" else ""),
        f"- frames: start {args.start}, step {args.step}, max {args.max_frames or 'all'}; window overlap {args.overlap}",
        f"- generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "Latency is per DA3 call after warm-up. `ms/frame` = total inference time / input frames.",
        "Window errors: DA3 relative pose between adjacent frames inside each window vs. the reference "
        "(scale-free, no chaining; same baseline for every N).",
        "ATE is RMSE of camera centres after Sim(3) alignment, as % of reference path length.",
        "Depth: at the COLMAP sparse points, after a per-frame median scale. Focal: |f - f_ref| / f_ref.",
        "",
        "| sequence | model | N | windows | latency ms (mean / p90) | ms/frame | win rot err deg (median) "
        "| win t-dir err deg (median) | ATE % | RPE rot deg | AbsRel | RMSE | δ1 | focal err % | posed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        tm = r.get("trajectory") or {}
        wm = r.get("window") or {}
        dm = r.get("depth") or {}
        lines.append(
            f"| {r['sequence']} | {r['model']} | {r['num_frames_per_window']} | {r['num_windows']} "
            f"| {_fmt(r['latency_ms_mean'], '{:.1f}')} / {_fmt(r['latency_ms_p90'], '{:.1f}')} "
            f"| {_fmt(r['infer_ms_per_frame'], '{:.1f}')} "
            f"| {_fmt(wm.get('rot_err_median_deg'))} | {_fmt(wm.get('trans_dir_err_median_deg'))} "
            f"| {_fmt(tm.get('ate_rmse_percent'))} | {_fmt(tm.get('rpe_rot_mean_deg'))} "
            f"| {_fmt(dm.get('abs_rel'), '{:.3f}')} | {_fmt(dm.get('rmse'), '{:.3f}')} "
            f"| {_fmt(dm.get('delta1'), '{:.3f}')} "
            f"| {_fmt(r.get('focal_err_percent'))} | {r['num_posed']}/{r['num_frames']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["all"], help=f"'all' or any of {list_model_names()}")
    parser.add_argument("--overlap", type=int, default=1, help="Window overlap (capped at N-1 per model)")
    parser.add_argument("--warmup", type=int, default=3, help="Warm-up inferences per model")
    parser.add_argument("--output-dir", default="output_da3_vo_benchmark")
    add_backend_args(parser)
    add_sequence_args(parser)
    args = parser.parse_args()

    models = list_model_names() if args.models == ["all"] else args.models
    sequences = load_sequences(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: List[dict] = []
    for model_name in models:
        try:
            rows.extend(benchmark_model(args, model_name, sequences, out_dir))
        except Exception as exc:
            logger.exception("Model %s failed", model_name)
            rows.append({"model": model_name, "error": str(exc)})

    ok_rows = [r for r in rows if "error" not in r]
    for sequence in sequences:
        trajs: Dict[str, dict] = {r["model"]: r["_aligned"] for r in ok_rows if r["sequence"] == sequence.name}
        plot_trajectories(
            out_dir / sequence.name / "trajectories.png",
            trajs,
            reference=sequence.ref_c2w,
            title=f"{sequence.name} (Sim3-aligned to reference)" if sequence.ref_c2w else sequence.name,
        )

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "results": clean}, f, indent=2)
    write_markdown(out_dir / "results.md", ok_rows, args)

    failed = [r for r in rows if "error" in r]
    for r in failed:
        logger.error("%s failed: %s", r["model"], r["error"])
    logger.info("Wrote %s and %s", out_dir / "results.json", out_dir / "results.md")


if __name__ == "__main__":
    main()
