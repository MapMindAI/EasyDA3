"""Localization benchmark: VGGT-μ on a query frame plus the map frames retrieved for it.

Each query runs through the model with the map frames global retrieval returned for it (`retrieval_initial`, 2
to 8, so N varies per query). The map frames' known camera-to-world poses fix the model's frame in the world: the
rotation is the chordal mean of R_map_world @ R_map_predicted^T, the translation the mean residual of the map
camera centres. `vggt_metric` keeps the model's metric scale; `vggt_scaled` also fits the scale to the map camera
centres (falls back to metric when they spread less than 5 cm; `fitted_scale` is then empty).

Reference poses: `localizer` (the EdgeMap localizer's result; failures count as misses) and `top1` (the pose of
the top-ranked retrieved map frame). Errors are against `gt_pose`.

Dataset layout: <data-root>/<pair>/frames/<query frame>/{query.jpg, retrieval_*.jpg, meta.json}, poses T_wc in
metres (see the dataset README).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from vggtmu.benchmarks.metrics import rotation_error

try:
    from .logging_utils import configure_logging, get_logger
    from .run_vggt_mu_onnx import DEFAULT_MODEL, VGGTMuOnnx, center_crop_resize
except ImportError:
    from logging_utils import configure_logging, get_logger
    from run_vggt_mu_onnx import DEFAULT_MODEL, VGGTMuOnnx, center_crop_resize

logger = get_logger(__name__)

METHODS = ("vggt_metric", "vggt_scaled", "localizer", "top1")
THRESHOLDS = ((0.25, 2.0), (0.5, 5.0), (1.0, 10.0))  # (metres, degrees)
MIN_SCALE_SPREAD_M = 0.05


def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def localize_query(predicted_c2w: np.ndarray, map_c2w: np.ndarray) -> tuple[np.ndarray, np.ndarray, float | None]:
    """World camera-to-world poses of the query (predicted_c2w[0]) from the map frames' known poses (map_c2w,
    matching predicted_c2w[1:]): at the model's scale, at the fitted scale, and the fitted scale (None when the
    map frames are too close together, and the second pose is the first)."""
    predicted_map = predicted_c2w[1:]
    rotation = project_to_rotation(sum(m[:3, :3] @ p[:3, :3].T for m, p in zip(map_c2w, predicted_map)))
    predicted_centres = predicted_map[:, :3, 3] @ rotation.T
    map_centres = map_c2w[:, :3, 3]
    predicted_offsets = predicted_centres - predicted_centres.mean(0)
    map_offsets = map_centres - map_centres.mean(0)
    fitted_scale = None
    if np.linalg.norm(map_offsets, axis=1).max() >= MIN_SCALE_SPREAD_M:
        fitted_scale = float((predicted_offsets * map_offsets).sum() / (predicted_offsets**2).sum())

    def query_pose(scale: float) -> np.ndarray:
        query_c2w = np.eye(4)
        query_c2w[:3, :3] = rotation @ predicted_c2w[0][:3, :3]
        query_c2w[:3, 3] = scale * rotation @ predicted_c2w[0][:3, 3] + (map_centres - scale * predicted_centres).mean(
            0
        )
        return query_c2w

    metric_c2w = query_pose(1.0)
    return metric_c2w, metric_c2w if fitted_scale is None else query_pose(fitted_scale), fitted_scale


def pose_error(estimate_c2w: np.ndarray | None, gt_c2w: np.ndarray) -> tuple[float, float]:
    """(translation metres, rotation degrees); infinite when there is no estimate."""
    if estimate_c2w is None:
        return float("inf"), float("inf")
    return float(np.linalg.norm(estimate_c2w[:3, 3] - gt_c2w[:3, 3])), rotation_error(
        estimate_c2w[:3, :3], gt_c2w[:3, :3]
    )


def evaluate_pair(model: VGGTMuOnnx, pair_dir: Path) -> list[dict]:
    """One row per query; queries with no retrieved map frames count as misses for the VGGT-μ and top1 poses."""
    rows = []
    frame_dirs = sorted((pair_dir / "frames").iterdir())
    for index, frame_dir in enumerate(frame_dirs):
        meta = json.loads((frame_dir / "meta.json").read_text())
        retrieved = meta.get("retrieval_initial", [])
        localized = meta["localized_pose"]
        estimates = dict.fromkeys(METHODS)
        if localized and meta["localization"] != "failed":
            estimates["localizer"] = np.array(localized["T_wc"])
        row = {
            "query_frame": meta["query_frame"],
            "num_map_frames": len(retrieved),
            "localization": meta["localization"],
            "fitted_scale": None,
            "inference_ms": float("nan"),
        }
        if retrieved:
            map_c2w = np.array([r["pose"]["T_wc"] for r in retrieved])
            images = np.stack(
                [
                    center_crop_resize(cv2.imread(str(frame_dir / name)), model.width, model.height)[0]
                    for name in [meta["query_image"]] + [r["image"] for r in retrieved]
                ]
            )
            start = time.perf_counter()
            predicted_c2w, _ = model.predict(images)
            row["inference_ms"] = (time.perf_counter() - start) * 1000
            estimates["vggt_metric"], estimates["vggt_scaled"], row["fitted_scale"] = localize_query(
                predicted_c2w, map_c2w
            )
            estimates["top1"] = map_c2w[0]
        gt_c2w = np.array(meta["gt_pose"]["T_wc"])
        for method, estimate in estimates.items():
            row[f"{method}_t_m"], row[f"{method}_r_deg"] = pose_error(estimate, gt_c2w)
        rows.append(row)
        if (index + 1) % 200 == 0:
            logger.info("%s: %d/%d queries", pair_dir.name, index + 1, len(frame_dirs))
    return rows


def summarize(rows: list[dict]) -> dict:
    summary = {"queries": len(rows), "median_inference_ms": float(np.nanmedian([row["inference_ms"] for row in rows]))}
    for method in METHODS:
        translation_errors = np.array([row[f"{method}_t_m"] for row in rows])
        rotation_errors = np.array([row[f"{method}_r_deg"] for row in rows])
        stats = {
            f"recall_{metres}m_{degrees}deg": float(
                np.mean((translation_errors < metres) & (rotation_errors < degrees))
            )
            for metres, degrees in THRESHOLDS
        }
        stats["median_t_m"] = float(np.median(translation_errors))
        stats["median_r_deg"] = float(np.median(rotation_errors))
        summary[method] = stats
    return summary


def markdown_table(summaries: dict[str, dict]) -> str:
    recall_headers = [f"<{tm} m, {rd}°" for tm, rd in THRESHOLDS]
    lines = [
        "| Set | Queries | Method | " + " | ".join(recall_headers) + " | Median t (m) | Median r (°) |",
        "| --- | ---: | --- | " + " | ".join("---:" for _ in THRESHOLDS) + " | ---: | ---: |",
    ]
    for name, summary in summaries.items():
        for method in METHODS:
            stats = summary[method]
            recalls = [f"{100 * stats[f'recall_{tm}m_{rd}deg']:.1f}%" for tm, rd in THRESHOLDS]
            lines.append(
                f"| {name} | {summary['queries']} | {method} | "
                + " | ".join(recalls)
                + f" | {stats['median_t_m']:.3f} | {stats['median_r_deg']:.2f} |"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="Folder of <pair>/frames/<query frame>/")
    parser.add_argument("--pairs", nargs="+", help="Pair folder names (default: all)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--width", type=int, default=144, help="Model input width, a multiple of 16")
    parser.add_argument("--height", type=int, default=256, help="Model input height, a multiple of 16")
    parser.add_argument("--providers", nargs="+", help="onnxruntime providers (default: CUDA if available, then CPU)")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_localization"))
    args = parser.parse_args()

    pair_dirs = (
        [args.data_root / name for name in args.pairs]
        if args.pairs
        else sorted(p for p in args.data_root.iterdir() if (p / "frames").is_dir())
    )
    model = VGGTMuOnnx(args.model, args.width, args.height, args.providers)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows, summaries = [], {}
    for pair_dir in pair_dirs:
        rows = evaluate_pair(model, pair_dir)
        with open(args.output_dir / f"{pair_dir.name}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summaries[pair_dir.name] = summarize(rows)
        succeeded = [r for r in rows if r["localization"] == "success"]
        if succeeded:
            summaries[f"{pair_dir.name} (localizer success)"] = summarize(succeeded)
        all_rows += rows
        logger.info("%s: %d queries", pair_dir.name, len(rows))
    summaries["all"] = summarize(all_rows)

    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=1))
    table = markdown_table(summaries)
    (args.output_dir / "summary.md").write_text(table + "\n")
    logger.info("Results in %s\n%s", args.output_dir, table)


if __name__ == "__main__":
    configure_logging()
    main()
