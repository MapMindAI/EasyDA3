"""Localization benchmark: VGGT-μ on a query frame plus the map frames retrieved for it.

Each query runs through the model with the map frames global retrieval returned for it (`retrieval_initial`, so N
varies per query). Map translations are recentred on the mean map camera centre first. Two ways to place the query
in the map (`--conditioning`):
- `none`: images only, query first. The rotation is the chordal mean of R_map_world @ R_map_predicted^T, the
  translation the mean residual of the map camera centres, at the scale fitted to them (the model's metric scale
  when they spread less than 5 cm, and `fitted_scale` is then empty).
- `focals`, `poses`, `poses+focals`: the map poses (metric) and/or the focal lengths of all images go into the model
  as conditioning, map frames first and the query last (vggt-mu's localization protocol); with poses the model
  returns the query pose in the map frame directly.
`fitted_scale` and `alignment_rms_m` (RMS distance between the map camera centres and the aligned predicted ones)
come from the fit above, so they are empty with poses.

Reference poses: `localizer` (the EdgeMap localizer's result; failures count as misses) and `top1` (the pose of
the top-ranked retrieved map frame). Errors are against `gt_pose`.

Dataset layout: <data-root>/<pair>/frames/<query frame>/{query.jpg, retrieval_*.jpg, meta.json}, poses T_wc in
metres (see the dataset README). Outputs, per pair: <pair>.csv, one row per query with the errors and the VGGT-μ
query pose T_wc (`vggt_mu_t_*`, the camera centre, and `vggt_mu_q_*`, the rotation as w, x, y, z), empty when the
query had no map frames; and <pair>/<query frame>.json, the network outputs for fusion, in the map frame and metres:
image order, the given camera-to-world poses (the query's is an unused identity) and the predicted ones, given and
predicted focal lengths (original pixels), and per edge [i, j] (camera i to camera j) the confidence (sigmoid), the
relative pose T_j T_i^-1 (camera-from-world T) and its covariance; then the query pose with a covariance fused from
the map-to-query edges, and the ground-truth pose. Covariances are of the map pose [centre (m), rotation (rad, map
axes)] of camera j, or of the query, with camera i fixed at its given pose (the query at its estimate).
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from vggtmu.benchmarks.metrics import rotation_error
from vggtmu.conditioning import build_conditioning
from vggtmu.geometry import encoding_to_hmat, information_matrix

try:
    from .logging_utils import configure_logging, get_logger
    from .run_vggt_mu_onnx import DEFAULT_MODEL, VGGTMuOnnx, center_crop_resize
except ImportError:
    from logging_utils import configure_logging, get_logger
    from run_vggt_mu_onnx import DEFAULT_MODEL, VGGTMuOnnx, center_crop_resize

logger = get_logger(__name__)

METHODS = ("vggt_mu", "localizer", "top1")
THRESHOLDS = ((0.25, 2.0), (0.5, 5.0), (1.0, 10.0))  # (metres, degrees)
MIN_SCALE_SPREAD_M = 0.05
SOLVER_CONFIDENCE = 0.9  # vggt-mu's averaging solver drops edges below this confidence
POSE_COLUMNS = [f"vggt_mu_{name}" for name in ("t_x", "t_y", "t_z", "q_w", "q_x", "q_y", "q_z")]


def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def localize_query(
    predicted_c2w: np.ndarray, map_c2w: np.ndarray, is_map: np.ndarray
) -> tuple[np.ndarray, float | None, float]:
    """All predicted camera-to-world poses aligned to the map by the frames is_map, whose known poses are map_c2w
    (in order); the scale fitted to their camera centres (None when they are too close together: the model's metric
    scale is kept); and the RMS residual of those centres in metres."""
    predicted_map = predicted_c2w[is_map]
    rotation = project_to_rotation(sum(m[:3, :3] @ p[:3, :3].T for m, p in zip(map_c2w, predicted_map)))
    predicted_centres = predicted_map[:, :3, 3] @ rotation.T
    map_centres = map_c2w[:, :3, 3]
    predicted_offsets = predicted_centres - predicted_centres.mean(0)
    map_offsets = map_centres - map_centres.mean(0)
    fitted_scale = None
    if np.linalg.norm(map_offsets, axis=1).max() >= MIN_SCALE_SPREAD_M:
        fitted_scale = float((predicted_offsets * map_offsets).sum() / (predicted_offsets**2).sum())
    scale = 1.0 if fitted_scale is None else fitted_scale
    offset = (map_centres - scale * predicted_centres).mean(0)
    alignment_rms_m = float(np.sqrt(((scale * predicted_centres + offset - map_centres) ** 2).sum(1).mean()))
    aligned_c2w = predicted_c2w.copy()
    aligned_c2w[:, :3, :3] = rotation @ predicted_c2w[:, :3, :3]
    aligned_c2w[:, :3, 3] = scale * predicted_c2w[:, :3, 3] @ rotation.T + offset
    return aligned_c2w, fitted_scale, alignment_rms_m


def skew(vectors: np.ndarray) -> np.ndarray:
    matrices = np.zeros(vectors.shape[:-1] + (3, 3))
    matrices[..., 0, 1], matrices[..., 0, 2], matrices[..., 1, 2] = -vectors[..., 2], vectors[..., 1], -vectors[..., 0]
    return matrices - np.swapaxes(matrices, -1, -2)


def map_frame_outputs(
    anchor_c2w: np.ndarray,
    relative_pose_encoding: np.ndarray,
    relative_confidence: np.ndarray,
    relative_information: np.ndarray,
    translation_unit_m: float,
    query: int,
) -> dict[str, np.ndarray]:
    """The network's (N, N) relative poses and 6x6 information matrices in metres and in the map frame.

    vggt-mu models the true relative pose of edge [i, j] (camera i to camera j) as P Exp(e), e = [rho, omega] with
    information L L^T, rho in translation units. Anchoring camera i at anchor_c2w[i] turns e into the error of camera
    j's map pose [centre (m), rotation (rad, map axes)]; relative_covariance holds its covariance. query_covariance
    fuses the map-to-query edges kept by vggt-mu's solver as if they were independent."""
    relative_pose = encoding_to_hmat(torch.from_numpy(relative_pose_encoding).double()).numpy()
    relative_pose[..., :3, 3] *= translation_unit_m
    units = np.diag([translation_unit_m] * 3 + [1.0] * 3)
    error_covariance = units @ np.linalg.inv(relative_information.astype(np.float64)) @ units
    rotations, centres = anchor_c2w[:, :3, :3], anchor_c2w[:, :3, 3]
    jacobian = np.zeros(relative_information.shape)
    jacobian[..., :3, :3] = jacobian[..., 3:, 3:] = -rotations[:, None]
    jacobian[..., :3, 3:] = skew(centres[None] - centres[:, None]) @ rotations[:, None]
    relative_covariance = jacobian @ error_covariance @ np.swapaxes(jacobian, -1, -2)
    to_query = np.delete(np.arange(len(anchor_c2w)), query)
    kept = to_query[relative_confidence[to_query, query] > SOLVER_CONFIDENCE]
    if not len(kept):
        kept = to_query[[np.argmax(relative_confidence[to_query, query])]]
    query_information = sum(np.linalg.inv(relative_covariance[i, query]) for i in kept)
    return {
        "relative_pose": relative_pose,
        "relative_covariance": relative_covariance,
        "query_covariance": np.linalg.inv(query_information),
    }


def pose_error(estimate_c2w: np.ndarray | None, gt_c2w: np.ndarray) -> tuple[float, float]:
    """(translation metres, rotation degrees); infinite when there is no estimate."""
    if estimate_c2w is None:
        return float("inf"), float("inf")
    return float(np.linalg.norm(estimate_c2w[:3, 3] - gt_c2w[:3, 3])), rotation_error(
        estimate_c2w[:3, :3], gt_c2w[:3, :3]
    )


def intrinsics_matrix(intrinsics: dict) -> np.ndarray:
    return np.array([[intrinsics["fx"], 0, intrinsics["cx"]], [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1]])


def evaluate_pair(model: VGGTMuOnnx, pair_dir: Path, conditioning: str, frames_dir: Path) -> list[dict]:
    """One row per query; queries with no retrieved map frames count as misses for the VGGT-μ and top1 poses.
    Writes the network outputs of each query to frames_dir/<query frame>.json."""
    known_poses, known_focals = "poses" in conditioning, "focals" in conditioning
    frames_dir.mkdir(parents=True, exist_ok=True)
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
            "timestamp_ns": meta["timestamp_ns"],
            "num_map_frames": len(retrieved),
            "localization": meta["localization"],
            "fitted_scale": None,
            "alignment_rms_m": None,
            "inference_ms": float("nan"),
        }
        row.update(dict.fromkeys(POSE_COLUMNS))
        gt_c2w = np.array(meta["gt_pose"]["T_wc"])
        if retrieved:
            # Map frames first and the query last, as vggt-mu's localization protocol; without known poses the
            # query goes first, so the model's frame is the query's.
            names = [r["image"] for r in retrieved] + [meta["query_image"]]
            raw_K = [intrinsics_matrix(r["intrinsics"]) for r in retrieved] + [
                intrinsics_matrix(meta["query_intrinsics"])
            ]
            order = list(range(len(names))) if known_poses else [len(names) - 1] + list(range(len(names) - 1))
            crops = [
                center_crop_resize(cv2.imread(str(frame_dir / names[i])), model.width, model.height) for i in order
            ]
            images = np.stack([image for image, _ in crops])
            input_K = np.stack([np.linalg.inv(to_original) @ raw_K[i] for (_, to_original), i in zip(crops, order)])
            map_c2w = np.array([r["pose"]["T_wc"] for r in retrieved])
            centre = map_c2w[:, :3, 3].mean(0)
            local_map_c2w = map_c2w.copy()
            local_map_c2w[:, :3, 3] -= centre
            local_c2w = np.concatenate([local_map_c2w, np.eye(4)[None]])[order]  # the query's is a placeholder
            poses_w2c = torch.from_numpy(np.linalg.inv(local_c2w)).float()[None]
            is_map = torch.tensor([i < len(retrieved) for i in order])[None]
            cond = build_conditioning(
                poses_w2c,
                torch.from_numpy(input_K).float()[None],
                (model.height, model.width),
                is_map & known_poses,
                torch.full_like(is_map, known_focals),
                torch.tensor([True]),
            )
            start = time.perf_counter()
            predicted_c2w, predicted_K, outputs = model.predict(images, cond, poses_w2c)
            row["inference_ms"] = (time.perf_counter() - start) * 1000
            query = order.index(len(names) - 1)
            given_c2w = np.concatenate([map_c2w, np.eye(4)[None]])[order]  # the query's is a placeholder
            poses_used = bool(cond.pose_mask.any())  # vggt-mu drops them with < 2 distinct map cameras
            if poses_used:
                predicted_c2w[:, :3, 3] += centre
            else:
                predicted_c2w, row["fitted_scale"], row["alignment_rms_m"] = localize_query(
                    predicted_c2w, map_c2w[[i for i in order if i < len(retrieved)]], is_map[0].numpy()
                )
            pose = predicted_c2w[query]
            estimates["vggt_mu"] = pose
            values = [*pose[:3, 3], *Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)]
            row.update(zip(POSE_COLUMNS, map(float, values)))
            estimates["top1"] = map_c2w[0]
            to_original = np.stack([to_original for _, to_original in crops])
            information_cholesky, _ = information_matrix(torch.from_numpy(outputs["rel_l_params"][0]))
            if poses_used:
                translation_unit_m = float(cond.scale[0])
            else:
                translation_unit_m = float(np.exp(outputs["log_scale"][0])) * (row["fitted_scale"] or 1.0)
            anchor_c2w = given_c2w.copy()
            anchor_c2w[query] = pose
            relative_confidence = 1 / (1 + np.exp(-outputs["rel_conf"][0]))
            outputs_json = {
                "image_names": [names[i] for i in order],
                "query_index": query,
                "given_c2w": given_c2w,
                "predicted_c2w": predicted_c2w,
                "given_focal_px": np.stack([raw_K[i][[0, 1], [0, 1]] for i in order]),
                "predicted_focal_px": (to_original @ predicted_K)[:, [0, 1], [0, 1]],
                "relative_confidence": relative_confidence,
                **map_frame_outputs(
                    anchor_c2w,
                    outputs["rel_pose_enc"][0],
                    relative_confidence,
                    (information_cholesky @ information_cholesky.mT).numpy(),
                    translation_unit_m,
                    query,
                ),
                "query_c2w": pose,
                "gt_c2w": gt_c2w,
            }
            (frames_dir / f"{meta['query_frame']:05d}.json").write_text(
                json.dumps({key: np.asarray(value).tolist() for key, value in outputs_json.items()})
            )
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
    parser.add_argument(
        "--conditioning", choices=["none", "focals", "poses", "poses+focals"], default="none", help="Model inputs"
    )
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
        rows = evaluate_pair(model, pair_dir, args.conditioning, args.output_dir / pair_dir.name)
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
