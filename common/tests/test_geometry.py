import numpy as np
import pytest

from common.geometry import (
    align_to_map,
    fuse_covariances,
    project_to_rotation,
    relative_to_map_covariance,
    skew,
    query_covariances_from_solver_edges,
    relative_edge_to_query_covariance,
    vggt_mu_solver_edge_masks,
)


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """(..., 3) rotation vectors to (..., 3, 3) rotations (Rodrigues)."""
    angle = np.linalg.norm(omega, axis=-1)[..., None, None]
    k = skew(omega) / angle
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def so3_log(rotation: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotations to (..., 3) rotation vectors."""
    angle = np.arccos(np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1))[..., None]
    vee = np.stack(
        [
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ],
        axis=-1,
    )
    return vee * angle / (2 * np.sin(angle))


def random_c2w(rng: np.random.Generator, count: int, spread_m: float = 3.0) -> np.ndarray:
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, :3] = so3_exp(rng.normal(size=(count, 3)))
    poses[:, :3, 3] = rng.normal(scale=spread_m, size=(count, 3))
    return poses


def random_covariance(rng: np.random.Generator, scale: float) -> np.ndarray:
    root = rng.normal(size=(6, 6))
    return scale**2 * (root @ root.T / 6 + 0.1 * np.eye(6))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_skew_is_cross_product(rng):
    a, b = rng.normal(size=(2, 5, 3))
    np.testing.assert_allclose((skew(a) @ b[..., None])[..., 0], np.cross(a, b), atol=1e-12)


def test_project_to_rotation(rng):
    rotation = so3_exp(rng.normal(size=3))
    np.testing.assert_allclose(project_to_rotation(rotation), rotation, atol=1e-12)
    projected = project_to_rotation(rotation + 0.05 * rng.normal(size=(3, 3)))
    np.testing.assert_allclose(projected @ projected.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(projected) == pytest.approx(1.0)
    assert np.linalg.det(project_to_rotation(np.diag([1.0, 1.0, -1.0]))) == pytest.approx(1.0)


def test_align_to_map_recovers_similarity(rng):
    map_c2w = random_c2w(rng, 6)
    rotation, scale, offset = so3_exp(rng.normal(size=3)), 0.4, rng.normal(size=3)
    predicted_c2w = map_c2w.copy()
    predicted_c2w[:, :3, :3] = rotation.T @ map_c2w[:, :3, :3]
    predicted_c2w[:, :3, 3] = (map_c2w[:, :3, 3] - offset) @ rotation / scale
    is_map = np.arange(6) < 5
    aligned_c2w, fitted_scale, rms_m = align_to_map(predicted_c2w, map_c2w[is_map], is_map)
    np.testing.assert_allclose(aligned_c2w, map_c2w, atol=1e-9)
    assert fitted_scale == pytest.approx(scale)
    assert rms_m == pytest.approx(0.0, abs=1e-9)


def test_align_to_map_keeps_scale_when_map_frames_are_close(rng):
    map_c2w = random_c2w(rng, 3, spread_m=0.0)
    map_c2w[:, :3, 3] += rng.normal(scale=0.01, size=(3, 3))
    predicted_c2w = map_c2w.copy()
    predicted_c2w[:, :3, 3] *= 10
    _, fitted_scale, rms_m = align_to_map(predicted_c2w, map_c2w, np.ones(3, bool))
    assert fitted_scale is None
    assert rms_m > 0


def test_relative_to_map_covariance_matches_monte_carlo(rng):
    """Perturb T_j T_i^-1 (w2c) by Exp(e), e ~ N(0, inverse information) in translation units; compare the sampled
    covariance of camera j's map-pose error with the first-order one."""
    anchor_c2w = random_c2w(rng, 3)
    translation_unit_m = 2.5
    error_covariance = np.stack([[random_covariance(rng, 1e-3) for _ in range(3)] for _ in range(3)])
    covariance = relative_to_map_covariance(anchor_c2w, np.linalg.inv(error_covariance), translation_unit_m)
    anchor_w2c = np.linalg.inv(anchor_c2w)
    for i, j in [(0, 1), (2, 0), (1, 2)]:
        relative = anchor_w2c[j] @ anchor_c2w[i]
        errors = rng.multivariate_normal(np.zeros(6), error_covariance[i, j], size=20000)
        perturbation = np.tile(np.eye(4), (len(errors), 1, 1))
        perturbation[:, :3, :3] = so3_exp(errors[:, 3:])
        perturbation[:, :3, 3] = translation_unit_m * errors[:, :3]
        c2w = np.linalg.inv(relative @ perturbation @ anchor_w2c[i])
        centre_error = c2w[:, :3, 3] - anchor_c2w[j, :3, 3]
        rotation_error = so3_log(c2w[:, :3, :3] @ anchor_c2w[j, :3, :3].T)
        samples = np.concatenate([centre_error, rotation_error], axis=1)
        sampled = np.cov(samples.T)
        np.testing.assert_allclose(covariance[i, j], sampled, atol=0.05 * np.abs(sampled).max())


def test_relative_to_map_covariance_translation_units(rng):
    anchor_c2w = random_c2w(rng, 2)
    information = np.linalg.inv(np.stack([[random_covariance(rng, 0.1) for _ in range(2)] for _ in range(2)]))
    base = relative_to_map_covariance(anchor_c2w, information, 1.0)
    scaled = relative_to_map_covariance(anchor_c2w, information, 3.0)
    np.testing.assert_allclose(scaled[0, 1, 3:, 3:], base[0, 1, 3:, 3:], atol=1e-12)
    assert np.trace(scaled[0, 1, :3, :3]) > np.trace(base[0, 1, :3, :3])
    for covariance in scaled.reshape(-1, 6, 6):
        np.testing.assert_allclose(covariance, covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(covariance).min() > 0


def test_fuse_covariances(rng):
    covariance = random_covariance(rng, 0.2)
    np.testing.assert_allclose(fuse_covariances(np.stack([covariance, covariance])), covariance / 2, atol=1e-12)
    np.testing.assert_allclose(fuse_covariances(covariance[None]), covariance, atol=1e-12)



def se3_exp(xi: np.ndarray) -> np.ndarray:
    rho, omega = xi[:3], xi[3:]
    theta = np.linalg.norm(omega)
    W = skew(omega)
    if theta < 1e-8:
        V = np.eye(3) + 0.5 * W + (W @ W) / 6
    else:
        V = np.eye(3) + (1 - np.cos(theta)) / theta**2 * W + (theta - np.sin(theta)) / theta**3 * (W @ W)
    T = np.eye(4)
    T[:3, :3] = so3_exp(omega)
    T[:3, 3] = V @ rho
    return T


def test_vggt_mu_solver_edge_masks_match_upper_triangle_and_bridge_policy():
    confidence = np.zeros((4, 4))
    confidence[0, 1] = 0.95
    confidence[2, 3] = 0.96
    confidence[2, 1] = 0.999
    confidence[0, 2] = 0.80
    confidence[1, 3] = 0.70

    rotation, translation = vggt_mu_solver_edge_masks(confidence, 0.9)

    assert rotation[0, 1] and rotation[0, 2] and rotation[2, 3]
    assert not rotation[1, 2]
    assert translation[2, 1]
    assert translation[0, 2] and translation[2, 0]
    np.testing.assert_array_equal(rotation, np.triu(translation, 1))


def test_forward_and_reverse_query_covariances_match_monte_carlo(rng):
    anchors = random_c2w(rng, 3)
    translation_unit_m = 2.5

    for source, target, query in ((0, 2, 2), (2, 0, 2)):
        error_covariance = random_covariance(rng, 1e-3)
        information = np.zeros((3, 3, 6, 6))
        information[source, target] = np.linalg.inv(error_covariance)
        predicted = anchors[query]
        covariance = relative_edge_to_query_covariance(
            anchors, information, translation_unit_m, query, source, target
        )

        samples = rng.multivariate_normal(np.zeros(6), error_covariance, size=30000)
        pose_errors = []
        if target == query:
            source_w2c = np.linalg.inv(anchors[source])
            relative = np.linalg.inv(predicted) @ anchors[source]
            for sample in samples:
                perturbation = se3_exp(np.r_[translation_unit_m * sample[:3], sample[3:]])
                actual = np.linalg.inv(relative @ perturbation @ source_w2c)
                delta_position = actual[:3, 3] - predicted[:3, 3]
                delta_rotation = so3_log(actual[:3, :3] @ predicted[:3, :3].T)
                pose_errors.append(np.r_[delta_position, delta_rotation])
        else:
            target_c2w = anchors[target]
            relative = np.linalg.inv(target_c2w) @ predicted
            for sample in samples:
                perturbation = se3_exp(np.r_[translation_unit_m * sample[:3], sample[3:]])
                actual = target_c2w @ relative @ perturbation
                delta_position = actual[:3, 3] - predicted[:3, 3]
                delta_rotation = so3_log(actual[:3, :3] @ predicted[:3, :3].T)
                pose_errors.append(np.r_[delta_position, delta_rotation])

        sampled_covariance = np.cov(np.asarray(pose_errors).T)
        np.testing.assert_allclose(covariance, sampled_covariance, rtol=0.06, atol=1e-9)


def test_query_covariance_uses_query_first_reverse_edges(rng):
    anchors = random_c2w(rng, 4)
    confidence = np.zeros((4, 4))
    confidence[0, 1] = 0.95
    confidence[0, 2] = 0.96
    confidence[0, 3] = 0.97
    confidence[1, 2] = 0.95
    confidence[1, 3] = 0.95
    confidence[2, 3] = 0.95
    information = np.tile(np.eye(6), (4, 4, 1, 1)) * 100

    result = query_covariances_from_solver_edges(anchors, information, confidence, 1.0, query=0)

    np.testing.assert_array_equal(result["edge_pairs"][:, 0], np.zeros(3, dtype=int))
    assert len(result["translation_edge_pairs"]) >= len(result["edge_pairs"])
    assert np.linalg.eigvalsh(result["single"]).min() > 0
    assert np.linalg.eigvalsh(result["multi"]).min() > 0
    assert np.trace(result["multi"]) < np.trace(result["single"])


def test_query_covariance_uses_map_first_forward_edges(rng):
    anchors = random_c2w(rng, 4)
    confidence = np.zeros((4, 4))
    confidence[0, 1:4] = 0.95
    confidence[1, 2:4] = 0.95
    confidence[2, 3] = 0.95
    information = np.tile(np.eye(6), (4, 4, 1, 1)) * 100

    result = query_covariances_from_solver_edges(anchors, information, confidence, 1.0, query=3)

    np.testing.assert_array_equal(result["edge_pairs"][:, 1], np.full(3, 3, dtype=int))
