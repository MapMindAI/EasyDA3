"""Pose and covariance helpers shared by the applications (numpy only).

Poses are 4x4 camera-to-world (c2w) or world-to-camera (w2c) matrices. A map-frame pose error is
[centre (m), rotation (rad, map axes)]: the true centre is p + delta_p and the true rotation Exp(delta_theta) R.
"""

import numpy as np

MIN_SCALE_SPREAD_M = 0.05


def skew(vectors: np.ndarray) -> np.ndarray:
    """(..., 3) vectors to (..., 3, 3) cross-product matrices: skew(a) @ b == a x b."""
    matrices = np.zeros(vectors.shape[:-1] + (3, 3))
    matrices[..., 0, 1], matrices[..., 0, 2], matrices[..., 1, 2] = -vectors[..., 2], vectors[..., 1], -vectors[..., 0]
    return matrices - np.swapaxes(matrices, -1, -2)


def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    """The rotation closest to a 3x3 matrix (Frobenius norm)."""
    u, _, vt = np.linalg.svd(matrix)
    return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt


def align_to_map(
    predicted_c2w: np.ndarray, map_c2w: np.ndarray, is_map: np.ndarray
) -> tuple[np.ndarray, float | None, float]:
    """All predicted c2w poses aligned to the map by the frames is_map, whose known poses are map_c2w (in order).

    Returns the aligned poses; the scale fitted to the map camera centres (None when they spread less than
    MIN_SCALE_SPREAD_M: the predicted scale is kept); and the RMS residual of those centres in metres."""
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


def relative_to_map_covariance(
    anchor_c2w: np.ndarray, relative_information: np.ndarray, translation_unit_m: float
) -> np.ndarray:
    """(N, N, 6, 6) map-frame covariances from relative-pose information matrices.

    Edge [i, j] models the true relative pose T_j T_i^-1 (w2c) as P Exp(e), e = [rho, omega] in camera i's frame with
    information relative_information[i, j], rho in units of translation_unit_m metres. With camera i fixed at
    anchor_c2w[i], entry [i, j] is the covariance of camera j's map-pose error (first order)."""
    units = np.diag([translation_unit_m] * 3 + [1.0] * 3)
    error_covariance = units @ np.linalg.inv(relative_information.astype(np.float64)) @ units
    rotations, centres = anchor_c2w[:, :3, :3], anchor_c2w[:, :3, 3]
    jacobian = np.zeros(relative_information.shape)
    jacobian[..., :3, :3] = jacobian[..., 3:, 3:] = -rotations[:, None]
    jacobian[..., :3, 3:] = skew(centres[None] - centres[:, None]) @ rotations[:, None]
    return jacobian @ error_covariance @ np.swapaxes(jacobian, -1, -2)


def fuse_covariances(covariances: np.ndarray) -> np.ndarray:
    """Covariance of the information-weighted fusion of independent estimates, (K, 6, 6) -> (6, 6)."""
    return np.linalg.inv(np.linalg.inv(covariances).sum(0))
