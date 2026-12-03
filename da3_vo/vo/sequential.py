"""SequentialDA3VO: sliding windows over consecutive frames with `overlap` shared frames.

The window scale comes from the depth ratio on the shared frames and the rigid part from the newest shared frame.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..logging_utils import get_logger
from ..model.backends import DA3Backend, DA3Prediction
from .base import DA3VOBase, WindowAlignment, scale_pose_translation

logger = get_logger(__name__)


def robust_depth_ratio(
    depth_ref: np.ndarray,
    depth_new: np.ndarray,
    conf_ref: Optional[np.ndarray] = None,
    conf_new: Optional[np.ndarray] = None,
    conf_quantile: float = 0.5,
    min_pixels: int = 100,
) -> Optional[float]:
    """Median of depth_ref / depth_new over confident, valid pixels (None if too few)."""

    valid = np.isfinite(depth_ref) & np.isfinite(depth_new) & (depth_ref > 1e-6) & (depth_new > 1e-6)
    for conf in (conf_ref, conf_new):
        if conf is not None and conf_quantile > 0:
            finite = conf[np.isfinite(conf)]
            if finite.size:
                valid &= conf >= np.quantile(finite, conf_quantile)
    if int(valid.sum()) < min_pixels:
        return None
    return float(np.median(depth_ref[valid] / depth_new[valid]))


class SequentialDA3VO(DA3VOBase):
    """Sliding windows over consecutive frames.

    Windows start every `stride = N - overlap` frames: [0, N), [stride, stride + N), ...
    finish() adds one last window ending at the newest frame if some frames are still unposed.
    """

    def __init__(
        self,
        backend: DA3Backend,
        overlap: int = 1,
        conf_quantile: float = 0.5,
        keep_depth: bool = False,
    ):
        super().__init__(backend, keep_depth=keep_depth)
        if not 1 <= overlap < self.num_frames:
            raise ValueError(f"overlap must be in [1, {self.num_frames - 1}] for {self.spec.name}, got {overlap}")
        self.overlap = int(overlap)
        self.stride = self.num_frames - self.overlap
        self.conf_quantile = float(conf_quantile)
        self._next_start = 0

    def next_window_frame_ids(self, final: bool) -> Optional[List[int]]:
        latest = self.next_frame_id - 1
        if not final:
            if latest < self._next_start + self.num_frames - 1:
                return None
            start = self._next_start
            self._next_start += self.stride
            return list(range(start, start + self.num_frames))

        if all(f.pose_c2w is not None for f in self.frames.values()):
            return None
        if self.next_frame_id < self.num_frames:
            logger.warning(
                "Only %d frames, %s needs %d: cannot pose them", self.next_frame_id, self.spec.name, self.num_frames
            )
            return None
        self._next_start = self.next_frame_id
        return list(range(latest - self.num_frames + 1, latest + 1))

    def align_window(
        self, frame_ids: Sequence[int], prediction: DA3Prediction, local_c2w: np.ndarray
    ) -> WindowAlignment:
        if not self.windows:
            # First window defines the world: first frame at the origin, DA3 scale.
            return WindowAlignment(scale=1.0, world_from_window=np.linalg.inv(local_c2w[0]))

        shared = [
            i
            for i, fid in enumerate(frame_ids)
            if self.frames[fid].pose_c2w is not None and self.frames[fid].depth is not None
        ]
        if not shared:
            raise RuntimeError(f"Window {frame_ids} shares no posed frame with the trajectory")

        ratios = []
        for i in shared:
            frame = self.frames[frame_ids[i]]
            ratio = robust_depth_ratio(
                frame.depth,
                prediction.depth[i],
                frame.depth_conf,
                prediction.depth_conf[i],
                conf_quantile=self.conf_quantile,
            )
            if ratio is not None and np.isfinite(ratio) and ratio > 0:
                ratios.append(ratio)

        if ratios:
            scale = float(np.median(ratios))
        else:
            scale = self.windows[-1].alignment.scale
            logger.warning("No valid depth overlap for window %s; reusing previous scale %.4f", frame_ids, scale)

        anchor = shared[-1]  # newest shared frame: closest to the new frames
        anchor_pose = self.frames[frame_ids[anchor]].pose_c2w
        world_from_window = anchor_pose @ np.linalg.inv(scale_pose_translation(local_c2w[anchor], scale))
        return WindowAlignment(scale=scale, world_from_window=world_from_window, num_shared_frames=len(shared))
