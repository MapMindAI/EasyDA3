"""Trajectory, depth and focal metrics against a reference (COLMAP).

All poses are 4x4 camera-to-world. The VO trajectory has an arbitrary origin and scale, so global metrics first
align it to the reference with a Sim(3) (Umeyama on camera centres). Depth is compared at the reference's sparse
points after a per-frame median scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..model.preprocess import CropResize


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Find s, R, t minimising || dst - (s R src + t) ||. src, dst: (N, 3)."""

    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.shape[0] < 3:
        raise ValueError("umeyama_sim3 needs two (N>=3, 3) arrays of equal shape")

    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d

    cov = xd.T @ xs / src.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    var_s = (xs**2).sum() / src.shape[0]
    scale = float(np.trace(np.diag(D) @ S) / var_s) if var_s > 0 else 1.0
    t = mu_d - scale * R @ mu_s
    return scale, R, t


def rotation_angle_deg(R: np.ndarray) -> float:
    cos = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def angle_between_deg(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))


def relative_pose(c2w_a: np.ndarray, c2w_b: np.ndarray) -> np.ndarray:
    """Pose of camera b expressed in camera a."""
    return np.linalg.inv(c2w_a) @ c2w_b


@dataclass
class TrajectoryMetrics:
    num_frames: int
    ate_rmse: float  # reference units, after Sim(3)
    ate_rmse_percent: float  # ate_rmse / reference path length * 100
    rpe_trans_rmse: float  # per-step translation error, reference units, after Sim(3) scale
    rpe_rot_mean_deg: float  # per-step rotation error
    path_length: float  # reference path length
    sim3_scale: float

    def to_dict(self) -> dict:
        return asdict(self)


def trajectory_metrics(est_c2w: Dict[int, np.ndarray], ref_c2w: Dict[int, np.ndarray]) -> Optional[TrajectoryMetrics]:
    ids = sorted(set(est_c2w) & set(ref_c2w))
    if len(ids) < 3:
        return None

    est = np.stack([est_c2w[i] for i in ids])
    ref = np.stack([ref_c2w[i] for i in ids])
    scale, R, t = umeyama_sim3(est[:, :3, 3], ref[:, :3, 3])

    aligned_centers = (scale * (R @ est[:, :3, 3].T)).T + t
    ate = np.linalg.norm(aligned_centers - ref[:, :3, 3], axis=1)
    path_length = float(np.linalg.norm(np.diff(ref[:, :3, 3], axis=0), axis=1).sum())

    trans_err, rot_err = [], []
    for a, b in zip(range(len(ids) - 1), range(1, len(ids))):
        rel_est = relative_pose(est[a], est[b])
        rel_ref = relative_pose(ref[a], ref[b])
        trans_err.append(np.linalg.norm(scale * rel_est[:3, 3] - rel_ref[:3, 3]))
        rot_err.append(rotation_angle_deg(rel_est[:3, :3].T @ rel_ref[:3, :3]))

    ate_rmse = float(np.sqrt(np.mean(ate**2)))
    return TrajectoryMetrics(
        num_frames=len(ids),
        ate_rmse=ate_rmse,
        ate_rmse_percent=100.0 * ate_rmse / path_length if path_length > 0 else float("nan"),
        rpe_trans_rmse=float(np.sqrt(np.mean(np.square(trans_err)))),
        rpe_rot_mean_deg=float(np.mean(rot_err)),
        path_length=path_length,
        sim3_scale=float(scale),
    )


@dataclass
class WindowMetrics:
    """Scale-free accuracy of DA3 poses inside each window, independent of chaining between windows."""

    num_pairs: int
    rot_err_mean_deg: float  # relative rotation error over the selected frame pairs inside each window
    rot_err_median_deg: float
    trans_dir_err_mean_deg: float  # angle between relative translation directions
    trans_dir_err_median_deg: float

    def to_dict(self) -> dict:
        return asdict(self)


def window_metrics(
    windows: Sequence[Tuple[Sequence[int], np.ndarray]],
    ref_c2w: Dict[int, np.ndarray],
    min_ref_baseline: float = 0.0,
    pairs: str = "adjacent",
) -> Optional[WindowMetrics]:
    """windows: (frame_ids, local_c2w (N, 4, 4)) per DA3 window.

    pairs="adjacent": frames (k-1, k) of each window. Same baseline for every N, so comparable across models.
    pairs="first": frames (0, k). Baselines grow with N, so larger windows score worse on this by construction.
    """

    if pairs not in ("adjacent", "first"):
        raise ValueError("pairs must be 'adjacent' or 'first'")

    rot_err: List[float] = []
    dir_err: List[float] = []
    for frame_ids, local_c2w in windows:
        for k in range(1, len(frame_ids)):
            a = k - 1 if pairs == "adjacent" else 0
            if frame_ids[a] not in ref_c2w or frame_ids[k] not in ref_c2w:
                continue
            rel_est = relative_pose(local_c2w[a], local_c2w[k])
            rel_ref = relative_pose(ref_c2w[frame_ids[a]], ref_c2w[frame_ids[k]])
            rot_err.append(rotation_angle_deg(rel_est[:3, :3].T @ rel_ref[:3, :3]))
            if np.linalg.norm(rel_ref[:3, 3]) > min_ref_baseline:
                angle = angle_between_deg(rel_est[:3, 3], rel_ref[:3, 3])
                if angle is not None:
                    dir_err.append(angle)

    if not rot_err:
        return None
    return WindowMetrics(
        num_pairs=len(rot_err),
        rot_err_mean_deg=float(np.mean(rot_err)),
        rot_err_median_deg=float(np.median(rot_err)),
        trans_dir_err_mean_deg=float(np.mean(dir_err)) if dir_err else float("nan"),
        trans_dir_err_median_deg=float(np.median(dir_err)) if dir_err else float("nan"),
    )


def align_trajectory(est_c2w: Dict[int, np.ndarray], ref_c2w: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """Return est poses mapped into the reference frame with the Sim(3) from umeyama (for plotting)."""
    ids = sorted(set(est_c2w) & set(ref_c2w))
    if len(ids) < 3:
        return dict(est_c2w)
    s, R, t = umeyama_sim3(np.stack([est_c2w[i][:3, 3] for i in ids]), np.stack([ref_c2w[i][:3, 3] for i in ids]))
    out = {}
    for i, pose in est_c2w.items():
        p = np.eye(4)
        p[:3, :3] = R @ pose[:3, :3]
        p[:3, 3] = s * R @ pose[:3, 3] + t
        out[i] = p
    return out


@dataclass
class DepthMetrics:
    num_frames: int
    num_points: int
    abs_rel: float
    rmse: float  # reference units
    delta1: float  # fraction with max(d / d_ref, d_ref / d) < 1.25

    def to_dict(self) -> dict:
        return asdict(self)


def depth_metrics(
    samples: Sequence[Tuple[np.ndarray, CropResize, np.ndarray]], min_points: int = 20
) -> Optional[DepthMetrics]:
    """samples: (depth at model resolution, its CropResize, (M, 3) reference u, v, z in original pixels).

    Each frame's depth is scaled by median(z_ref / z) first; metrics are averaged over frames.
    """

    abs_rel, rmse, delta1, num_points = [], [], [], 0
    for depth, crop, uvz in samples:
        height, width = depth.shape
        cols = np.floor((uvz[:, 0] - crop.x0) / crop.scale).astype(np.int64)
        rows = np.floor((uvz[:, 1] - crop.y0) / crop.scale).astype(np.int64)
        inside = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height) & (uvz[:, 2] > 0)
        predicted = depth[rows[inside], cols[inside]].astype(np.float64)
        reference = uvz[inside, 2]
        valid = predicted > 0
        predicted, reference = predicted[valid], reference[valid]
        if predicted.size < min_points:
            continue
        predicted = predicted * np.median(reference / predicted)
        abs_rel.append(np.mean(np.abs(predicted - reference) / reference))
        rmse.append(np.sqrt(np.mean((predicted - reference) ** 2)))
        delta1.append(np.mean(np.maximum(predicted / reference, reference / predicted) < 1.25))
        num_points += predicted.size

    if not abs_rel:
        return None
    return DepthMetrics(
        num_frames=len(abs_rel),
        num_points=num_points,
        abs_rel=float(np.mean(abs_rel)),
        rmse=float(np.mean(rmse)),
        delta1=float(np.mean(delta1)),
    )


def focal_error_percent(samples: Sequence[Tuple[np.ndarray, CropResize, np.ndarray]]) -> Optional[float]:
    """samples: (DA3 K at model resolution, its CropResize, reference K in original pixels). Mean of |f - f_ref| / f_ref."""

    errors = []
    for K_model, crop, K_ref in samples:
        K = crop.intrinsics_to_original(K_model)
        errors.extend(abs(K[i, i] - K_ref[i, i]) / K_ref[i, i] for i in (0, 1))
    return float(100.0 * np.mean(errors)) if errors else None
