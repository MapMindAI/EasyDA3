"""Image preprocessing for the fixed-size DA3 models.

Images are center-cropped to the model aspect ratio and then resized, so the mapping between model pixels and
original pixels is a pure scale + offset and intrinsics stay exact (no anisotropic stretch).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CropResize:
    """Maps model pixels (u_m, v_m) to original pixels: u = u_m * scale + x0, v = v_m * scale + y0."""

    x0: float
    y0: float
    scale: float  # original pixels per model pixel
    orig_width: int
    orig_height: int

    def intrinsics_to_original(self, K_model: np.ndarray) -> np.ndarray:
        K = np.asarray(K_model, dtype=np.float64).copy()
        K[0, 0] *= self.scale
        K[1, 1] *= self.scale
        K[0, 2] = K[0, 2] * self.scale + self.x0
        K[1, 2] = K[1, 2] * self.scale + self.y0
        return K


def to_rgb(image: np.ndarray) -> np.ndarray:
    if image is None:
        raise ValueError("Input image is None")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def center_crop_resize(image_bgr: np.ndarray, width: int, height: int) -> tuple[np.ndarray, CropResize]:
    """Return a (3, height, width) float32 RGB tensor in [0, 1] and the crop/resize mapping."""

    rgb = to_rgb(image_bgr)
    orig_h, orig_w = rgb.shape[:2]
    target_aspect = width / height

    if orig_w / orig_h > target_aspect:
        crop_h = orig_h
        crop_w = int(round(orig_h * target_aspect))
    else:
        crop_w = orig_w
        crop_h = int(round(orig_w / target_aspect))

    x0 = (orig_w - crop_w) // 2
    y0 = (orig_h - crop_h) // 2
    cropped = rgb[y0 : y0 + crop_h, x0 : x0 + crop_w]

    interpolation = cv2.INTER_AREA if crop_w > width else cv2.INTER_LINEAR
    resized = cv2.resize(cropped, (width, height), interpolation=interpolation)

    tensor = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    mapping = CropResize(
        x0=float(x0),
        y0=float(y0),
        scale=crop_w / float(width),
        orig_width=int(orig_w),
        orig_height=int(orig_h),
    )
    return np.ascontiguousarray(tensor), mapping
