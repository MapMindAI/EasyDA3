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
    covariances = np.asarray(covariances, dtype=np.float64)
    if covariances.ndim != 3 or covariances.shape[1:] != (6, 6) or len(covariances) == 0:
        raise ValueError("covariances must have shape (K, 6, 6), K >= 1")
    identity = np.eye(6)
    information = np.linalg.solve(covariances, np.broadcast_to(identity, covariances.shape)).sum(0)
    covariance = np.linalg.solve(information, identity)
    return 0.5 * (covariance + covariance.T)



def vggt_mu_solver_edge_masks(
    relative_confidence: np.ndarray, conf_threshold: float = 0.9
) -> tuple[np.ndarray, np.ndarray]:
    """Return the directed edge masks used by VGGT-μ's averaging solver.

    Rotation averaging uses only the upper triangle. Translation averaging uses every selected direction.
    The solver adds the most-confident upper-triangle edges needed to connect the graph, marking both
    directions for each added edge.
    """
    confidence = np.asarray(relative_confidence, dtype=np.float64)
    if confidence.ndim != 2 or confidence.shape[0] != confidence.shape[1]:
        raise ValueError("relative_confidence must be a square (N, N) matrix")
    if not np.isfinite(confidence).all():
        raise ValueError("relative_confidence must contain only finite values")
    if not 0.0 <= conf_threshold <= 1.0:
        raise ValueError("conf_threshold must be in [0, 1]")

    count = confidence.shape[0]
    valid = confidence > conf_threshold
    np.fill_diagonal(valid, False)
    parent = np.arange(count)
    rank = np.zeros(count, dtype=np.int8)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    def union(first: int, second: int) -> bool:
        root_first, root_second = find(first), find(second)
        if root_first == root_second:
            return False
        if rank[root_first] < rank[root_second]:
            root_first, root_second = root_second, root_first
        parent[root_second] = root_first
        if rank[root_first] == rank[root_second]:
            rank[root_first] += 1
        return True

    upper_i, upper_j = np.triu_indices(count, 1)
    selected_upper = valid[upper_i, upper_j]
    for first, second in zip(upper_i[selected_upper], upper_j[selected_upper]):
        union(int(first), int(second))

    components = len({find(node) for node in range(count)})
    candidates = np.column_stack((upper_i, upper_j))[::-1]
    order = np.argsort(-confidence[candidates[:, 0], candidates[:, 1]], kind="stable")
    for first, second in candidates[order]:
        if components <= 1:
            break
        if union(int(first), int(second)):
            valid[first, second] = valid[second, first] = True
            components -= 1

    return np.triu(valid, 1), valid.copy()


def relative_edge_to_query_covariance(
    anchor_c2w: np.ndarray,
    relative_information: np.ndarray,
    translation_unit_m: float,
    query: int,
    source: int,
    target: int,
) -> np.ndarray:
    """Map-frame query-pose covariance from one directed VGGT-μ relative-pose edge.

    The edge predicts P = T_target T_source^-1 with right perturbation P_true = P Exp(e),
    e = [rho, omega] in the source-camera tangent frame. The returned error is
    [delta centre (m), delta rotation (rad, map axes)].
    """
    poses = np.asarray(anchor_c2w, dtype=np.float64)
    information = np.asarray(relative_information, dtype=np.float64)
    count = len(poses)
    if poses.shape != (count, 4, 4) or information.shape != (count, count, 6, 6):
        raise ValueError("expected anchor_c2w (N, 4, 4) and relative_information (N, N, 6, 6)")
    if query == source == target or query not in (source, target):
        raise ValueError("query must be exactly one endpoint of a directed edge")
    if not (0 <= query < count and 0 <= source < count and 0 <= target < count):
        raise IndexError("query and edge indices must be valid frame indices")
    if not np.isfinite(translation_unit_m) or translation_unit_m <= 0:
        raise ValueError("translation_unit_m must be finite and positive")

    units = np.diag([translation_unit_m] * 3 + [1.0] * 3)
    edge_information = 0.5 * (information[source, target] + information[source, target].T)
    error_covariance = units @ np.linalg.solve(edge_information, np.eye(6)) @ units
    jacobian = np.zeros((6, 6), dtype=np.float64)

    if target == query:
        source_rotation = poses[source, :3, :3]
        source_centre = poses[source, :3, 3]
        query_centre = poses[query, :3, 3]
        jacobian[:3, :3] = -source_rotation
        jacobian[:3, 3:] = skew(query_centre - source_centre) @ source_rotation
        jacobian[3:, 3:] = -source_rotation
    else:
        query_rotation = poses[query, :3, :3]
        jacobian[:3, :3] = query_rotation
        jacobian[3:, 3:] = query_rotation

    covariance = jacobian @ error_covariance @ jacobian.T
    return 0.5 * (covariance + covariance.T)


def query_covariances_from_solver_edges(
    anchor_c2w: np.ndarray,
    relative_information: np.ndarray,
    relative_confidence: np.ndarray,
    translation_unit_m: float,
    query: int,
    conf_threshold: float = 0.9,
) -> dict[str, np.ndarray]:
    """Single- and multi-edge query covariances using VGGT-μ's selected full-pose edges.

    Full 6D fusion uses upper-triangle edges consumed by rotation averaging; each is also consumed by
    translation averaging. Lower-triangle-only edges are translation-only factors and are not treated
    as full 6D pose measurements here.
    """
    confidence = np.asarray(relative_confidence, dtype=np.float64)
    rotation_mask, translation_mask = vggt_mu_solver_edge_masks(confidence, conf_threshold)
    count = len(confidence)
    if not 0 <= query < count:
        raise IndexError("query index must be a valid frame index")
    rows, columns = np.indices((count, count))
    incident_rotation = rotation_mask & ((rows == query) | (columns == query))
    incident_translation = translation_mask & ((rows == query) | (columns == query))
    edge_pairs = np.argwhere(incident_rotation)
    translation_edge_pairs = np.argwhere(incident_translation)
    if len(edge_pairs) == 0:
        raise ValueError("the query has no full-pose edge in the solver graph")

    edge_covariances = np.stack(
        [
            relative_edge_to_query_covariance(
                anchor_c2w, relative_information, translation_unit_m, query, int(source), int(target)
            )
            for source, target in edge_pairs
        ]
    )
    edge_confidence = confidence[edge_pairs[:, 0], edge_pairs[:, 1]]
    best = int(np.argmax(edge_confidence))
    return {
        "single": edge_covariances[best],
        "multi": fuse_covariances(edge_covariances),
        "edge_pairs": edge_pairs,
        "edge_confidence": edge_confidence,
        "translation_edge_pairs": translation_edge_pairs,
        "rotation_edge_mask": rotation_mask,
        "translation_edge_mask": translation_mask,
    }
