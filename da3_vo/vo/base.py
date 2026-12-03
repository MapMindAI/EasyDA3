"""DA3-only visual odometry.

No optical flow, no keyframe selection and no pose graph: every incoming image is a frame, frames are grouped
into windows of exactly N frames (N fixed by the ONNX model), DA3 predicts depth + poses for each window, and
each window is chained to the trajectory through frames it shares with already-posed windows.

DA3VOBase owns the bookkeeping (frame buffer, running the backend, storing poses/depth, trajectory output).
Subclasses decide *which* frames form the next window and *how* a window is aligned to the world:

    next_window_frame_ids(final) -> list of frame ids or None
    align_window(frame_ids, prediction, local_c2w) -> WindowAlignment

SequentialDA3VO (vo/sequential.py) is the default implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..logging_utils import get_logger
from ..model.backends import DA3Backend, DA3Prediction
from ..model.preprocess import CropResize, center_crop_resize


logger = get_logger(__name__)


def scale_pose_translation(pose: np.ndarray, scale: float) -> np.ndarray:
    out = np.asarray(pose, dtype=np.float64).copy()
    out[:3, 3] *= scale
    return out


@dataclass
class VOFrame:
    frame_id: int
    crop: CropResize
    tensor: Optional[np.ndarray] = None  # (3, H, W) model input; dropped once no future window needs it

    pose_c2w: Optional[np.ndarray] = None  # 4x4 in the VO world frame (first frame = identity)
    depth: Optional[np.ndarray] = None  # (H, W) model resolution, VO world scale, from the latest window
    depth_conf: Optional[np.ndarray] = None
    intrinsics_model: Optional[np.ndarray] = None  # 3x3 at model resolution
    window_id: Optional[int] = None  # window that set the pose

    @property
    def pose_w2c(self) -> Optional[np.ndarray]:
        return None if self.pose_c2w is None else np.linalg.inv(self.pose_c2w)

    @property
    def intrinsics_original(self) -> Optional[np.ndarray]:
        return None if self.intrinsics_model is None else self.crop.intrinsics_to_original(self.intrinsics_model)


@dataclass
class WindowAlignment:
    scale: float  # multiplies window-local translations and depth
    world_from_window: np.ndarray  # 4x4 rigid transform applied after scaling
    num_shared_frames: int = 0


@dataclass
class WindowRecord:
    window_id: int
    frame_ids: List[int]
    local_c2w: np.ndarray  # (N, 4, 4) raw DA3 poses (unscaled, window frame)
    alignment: WindowAlignment
    latency_ms: float


@dataclass
class VOStepResult:
    frame_id: int
    window_ran: bool = False
    window_id: Optional[int] = None
    window_frame_ids: List[int] = field(default_factory=list)
    posed_frame_ids: List[int] = field(default_factory=list)
    latency_ms: float = 0.0


class DA3VOBase(ABC):
    def __init__(self, backend: DA3Backend, keep_depth: bool = False):
        self.backend = backend
        self.spec = backend.spec
        self.num_frames = backend.num_frames
        self.keep_depth = bool(keep_depth)

        self.frames: Dict[int, VOFrame] = {}
        self.windows: List[WindowRecord] = []
        self.next_frame_id = 0

    # ------------------------------------------------------------------ subclass hooks

    @abstractmethod
    def next_window_frame_ids(self, final: bool) -> Optional[List[int]]:
        """Frame ids for the next DA3 window, or None if no window should run now.

        Called after every new frame with final=False, and repeatedly from finish() with final=True until it
        returns None.
        """

    @abstractmethod
    def align_window(
        self, frame_ids: Sequence[int], prediction: DA3Prediction, local_c2w: np.ndarray
    ) -> WindowAlignment:
        """Return the similarity that maps this window's local frame into the VO world frame."""

    def min_frame_id_needed(self) -> int:
        """Frames below this id never appear in a future window; their input tensors can be dropped."""
        return self.next_frame_id - self.num_frames

    # ------------------------------------------------------------------ public API

    def process_image(self, image_bgr: np.ndarray) -> VOStepResult:
        tensor, crop = center_crop_resize(image_bgr, self.spec.input_width, self.spec.input_height)
        frame_id = self.next_frame_id
        self.next_frame_id += 1
        self.frames[frame_id] = VOFrame(frame_id=frame_id, crop=crop, tensor=tensor)

        frame_ids = self.next_window_frame_ids(final=False)
        if frame_ids is None:
            return VOStepResult(frame_id=frame_id)
        return self._run_window(frame_ids, frame_id)

    def finish(self) -> List[VOStepResult]:
        """Run the remaining windows so every frame gets a pose (if possible)."""
        results = []
        while True:
            frame_ids = self.next_window_frame_ids(final=True)
            if frame_ids is None:
                break
            results.append(self._run_window(frame_ids, self.next_frame_id - 1))
        return results

    def trajectory_c2w(self) -> Dict[int, np.ndarray]:
        return {fid: f.pose_c2w.copy() for fid, f in sorted(self.frames.items()) if f.pose_c2w is not None}

    @property
    def window_latencies_ms(self) -> List[float]:
        return [w.latency_ms for w in self.windows]

    # ------------------------------------------------------------------ internals

    def _run_window(self, frame_ids: Sequence[int], trigger_frame_id: int) -> VOStepResult:
        frame_ids = [int(i) for i in frame_ids]
        missing = [i for i in frame_ids if self.frames[i].tensor is None]
        if missing:
            raise RuntimeError(f"Input tensors for frames {missing} were already released")

        prediction = self.backend.infer([self.frames[i].tensor for i in frame_ids])
        local_c2w = np.linalg.inv(prediction.extrinsics_w2c)
        alignment = self.align_window(frame_ids, prediction, local_c2w)

        window_id = len(self.windows)
        self.windows.append(
            WindowRecord(
                window_id=window_id,
                frame_ids=frame_ids,
                local_c2w=local_c2w,
                alignment=alignment,
                latency_ms=prediction.latency_ms,
            )
        )
        posed = self._integrate_window(window_id, frame_ids, prediction, local_c2w, alignment)
        self._release_unneeded()

        return VOStepResult(
            frame_id=trigger_frame_id,
            window_ran=True,
            window_id=window_id,
            window_frame_ids=frame_ids,
            posed_frame_ids=posed,
            latency_ms=prediction.latency_ms,
        )

    def _integrate_window(
        self,
        window_id: int,
        frame_ids: Sequence[int],
        prediction: DA3Prediction,
        local_c2w: np.ndarray,
        alignment: WindowAlignment,
    ) -> List[int]:
        posed = []
        for i, frame_id in enumerate(frame_ids):
            frame = self.frames[frame_id]
            if frame.pose_c2w is None:
                frame.pose_c2w = alignment.world_from_window @ scale_pose_translation(local_c2w[i], alignment.scale)
                frame.window_id = window_id
                frame.intrinsics_model = prediction.intrinsics[i].copy()
                posed.append(frame_id)
            # Always keep the newest depth: the next window overlaps with this one.
            frame.depth = prediction.depth[i] * np.float32(alignment.scale)
            frame.depth_conf = prediction.depth_conf[i]
        return posed

    def _release_unneeded(self) -> None:
        keep_from = self.min_frame_id_needed()
        for frame_id, frame in self.frames.items():
            if frame_id >= keep_from:
                continue
            frame.tensor = None
            if not self.keep_depth:
                frame.depth = None
                frame.depth_conf = None
