import math

import numpy as np
import pytest

from da3_vo.model.backends import DA3Backend
from da3_vo.evaluation.metrics import (
    depth_metrics,
    focal_error_percent,
    trajectory_metrics,
    umeyama_sim3,
    window_metrics,
)
from da3_vo.model.specs import EXPORTED_ONNX_DIR, DA3ModelSpec, get_model_spec
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.vo.sequential import SequentialDA3VO

H, W = 28, 50  # small model resolution keeps the tests fast
PLANE_Z = 12.0
K_MODEL = np.array([[40.0, 0.0, W / 2], [0.0, 40.0, H / 2], [0.0, 0.0, 1.0]])


def yaw(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def make_gt_trajectory(n: int) -> list:
    poses = []
    for i in range(n):
        pose = np.eye(4)
        pose[:3, :3] = yaw(3.0 * math.sin(i * 0.3))
        pose[:3, 3] = [0.4 * i, 0.05 * math.sin(i), 0.15 * i]
        poses.append(pose)
    return poses


def plane_depth(c2w: np.ndarray) -> np.ndarray:
    """Depth map of the plane z = PLANE_Z seen from camera c2w."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    rays = np.stack([(u - K_MODEL[0, 2]) / K_MODEL[0, 0], (v - K_MODEL[1, 2]) / K_MODEL[1, 1], np.ones_like(u)], -1)
    rays_world_z = rays @ c2w[:3, :3].T
    return ((PLANE_Z - c2w[2, 3]) / rays_world_z[..., 2]).astype(np.float32)


class FakeDA3Backend(DA3Backend):
    """Returns exact geometry for the frames it is given, in the window's first-camera frame at a random scale.

    Frame identity is read from the tensor: pixel [0, 0, 0] holds frame_id / 1000.
    """

    def __init__(self, num_frames: int, gt_poses: list, seed: int = 0):
        super().__init__(DA3ModelSpec("fake", "fake", num_frames, input_width=W, input_height=H))
        self.gt = gt_poses
        self.rng = np.random.default_rng(seed)
        self.calls = []

    def _infer_raw(self, x):
        ids = [int(round(float(x[0, k, 0, 0, 0]) * 1000)) for k in range(x.shape[1])]
        self.calls.append(ids)
        scale = float(self.rng.uniform(0.3, 3.0))
        base_inv = np.linalg.inv(self.gt[ids[0]])
        depth, ext = [], []
        for i in ids:
            local = base_inv @ self.gt[i]
            local[:3, 3] *= scale
            ext.append(np.linalg.inv(local)[:3, :4])
            depth.append(plane_depth(self.gt[i]) * scale)
        n = len(ids)
        return {
            "depth": np.stack(depth)[None],
            "depth_conf": np.ones((1, n, H, W), np.float32),
            "intrinsics": np.tile(K_MODEL, (1, n, 1, 1)),
            "extrinsics": np.stack(ext)[None],
        }


def tagged_image(frame_id: int) -> np.ndarray:
    # BGR uint8 image already at model size; red channel of pixel (0, 0) encodes the id (RGB[0] after conversion).
    img = np.zeros((H, W, 3), np.uint8)
    img[0, 0, 2] = frame_id  # R in BGR
    return img


def run_vo(num_frames: int, overlap: int, n_images: int):
    gt = make_gt_trajectory(n_images)
    backend = FakeDA3Backend(num_frames, gt)
    vo = SequentialDA3VO(backend, overlap=overlap)
    # Tag tensors right after creation, before any window can run on them.
    original = vo.next_window_frame_ids

    def tag_then_schedule(final):
        for fid, frame in vo.frames.items():
            if frame.tensor is not None:
                frame.tensor[0, 0, 0] = fid / 1000.0
        return original(final)

    vo.next_window_frame_ids = tag_then_schedule
    for i in range(n_images):
        vo.process_image(tagged_image(i))
    vo.finish()
    return vo, backend, {i: p for i, p in enumerate(gt)}


@pytest.mark.parametrize("num_frames,overlap", [(2, 1), (5, 1), (5, 2), (10, 1), (10, 4)])
def test_sequential_vo_recovers_trajectory(num_frames, overlap):
    vo, backend, gt = run_vo(num_frames, overlap, n_images=23)
    traj = vo.trajectory_c2w()

    assert sorted(traj) == list(range(23))
    for ids in backend.calls:
        assert len(ids) == num_frames
        assert ids == list(range(ids[0], ids[0] + num_frames))

    metrics = trajectory_metrics(traj, gt)
    assert metrics.ate_rmse < 1e-6
    assert metrics.rpe_rot_mean_deg < 1e-4

    # The first frame is the world origin and VO scale is the first window's scale.
    np.testing.assert_allclose(traj[0], np.eye(4), atol=1e-9)


def test_window_schedule_and_final_window():
    vo, backend, _ = run_vo(num_frames=5, overlap=1, n_images=11)
    # stride 4: [0..4], [4..8], then the final window covers the last 5 frames [6..10].
    assert backend.calls == [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8], [6, 7, 8, 9, 10]]
    assert len(vo.trajectory_c2w()) == 11


def test_too_few_frames_leaves_frames_unposed():
    vo, backend, _ = run_vo(num_frames=10, overlap=1, n_images=6)
    assert backend.calls == []
    assert vo.trajectory_c2w() == {}


def test_overlap_must_be_valid():
    backend = FakeDA3Backend(2, make_gt_trajectory(3))
    with pytest.raises(ValueError):
        SequentialDA3VO(backend, overlap=2)


def test_window_metrics_zero_for_exact_poses():
    vo, _, gt = run_vo(num_frames=5, overlap=1, n_images=13)
    wm = window_metrics([(w.frame_ids, w.local_c2w) for w in vo.windows], gt)
    assert wm.rot_err_mean_deg < 1e-4
    assert wm.trans_dir_err_mean_deg < 1e-3


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(20, 3))
    R = yaw(30.0)
    dst = 2.5 * src @ R.T + np.array([1.0, -2.0, 0.5])
    s, R_est, t = umeyama_sim3(src, dst)
    assert s == pytest.approx(2.5)
    np.testing.assert_allclose(R_est, R, atol=1e-9)
    np.testing.assert_allclose(t, [1.0, -2.0, 0.5], atol=1e-9)


def test_center_crop_resize_keeps_intrinsics_consistent():
    image = np.zeros((1000, 1000, 3), np.uint8)
    tensor, crop = center_crop_resize(image, 504, 280)
    assert tensor.shape == (3, 280, 504)
    # 1000x1000 -> crop 1000x556 centred, scale 1000/504.
    assert crop.x0 == 0 and crop.y0 == 222
    K_model = np.array([[252.0, 0, 252.0], [0, 252.0, 140.0], [0, 0, 1]])
    K = crop.intrinsics_to_original(K_model)
    assert K[0, 0] == pytest.approx(500.0, rel=1e-3)
    assert K[0, 2] == pytest.approx(500.0, rel=1e-3)
    assert K[1, 2] == pytest.approx(222 + 140 * 1000 / 504, rel=1e-6)


def test_model_registry():
    spec = get_model_spec("da3_base_5")
    assert spec.num_frames == 5
    assert spec.onnx_filename == "da3_base_5_504x280.onnx"
    small_448 = get_model_spec("da3_small_5_448x252")
    assert small_448.onnx_path() == EXPORTED_ONNX_DIR / "da3_small_5_448x252.onnx"
    with pytest.raises(ValueError):
        get_model_spec("da3_huge_7")


def test_intrinsics_agree_across_resolutions():
    """The same camera seen at 504x280 and 448x252 maps back to the same original intrinsics."""
    image = np.zeros((1000, 1000, 3), np.uint8)
    K_original = np.array([[500.0, 0, 500.0], [0, 500.0, 500.0], [0, 0, 1]])
    for width, height in ((504, 280), (448, 252)):
        _, crop = center_crop_resize(image, width, height)
        K_model = K_original.copy()
        K_model[:2] /= crop.scale
        K_model[0, 2] -= crop.x0 / crop.scale
        K_model[1, 2] -= crop.y0 / crop.scale
        np.testing.assert_allclose(crop.intrinsics_to_original(K_model), K_original, atol=1e-9)
        assert focal_error_percent([(K_model, crop, K_original)]) == pytest.approx(0.0, abs=1e-9)


def test_depth_metrics_are_scale_free():
    image = np.zeros((1000, 1000, 3), np.uint8)
    _, crop = center_crop_resize(image, 448, 252)
    rng = np.random.default_rng(2)
    depth = rng.uniform(1.0, 10.0, size=(252, 448)).astype(np.float32)
    rows, cols = rng.integers(0, 252, 200), rng.integers(0, 448, 200)
    u = (cols + 0.5) * crop.scale + crop.x0
    v = (rows + 0.5) * crop.scale + crop.y0
    uvz = np.column_stack([u, v, 3.0 * depth[rows, cols]])
    exact = depth_metrics([(depth, crop, uvz)])
    assert exact.abs_rel == pytest.approx(0.0, abs=1e-6) and exact.delta1 == 1.0
    noisy = depth_metrics([(depth * rng.uniform(0.9, 1.1, size=depth.shape), crop, uvz)])
    assert 0.0 < noisy.abs_rel < 0.1
