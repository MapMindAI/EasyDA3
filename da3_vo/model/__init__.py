"""DA3 model access: ONNX model registry, inference backends, preprocessing."""

from __future__ import annotations

from .backends import DA3Backend, DA3Prediction, OnnxRuntimeDA3Backend, TritonDA3Backend, create_backend
from .preprocess import CropResize, center_crop_resize
from .specs import DEFAULT_MODEL, DEFAULT_ONNX_DIR, MODEL_SPECS, DA3ModelSpec, get_model_spec, list_model_names

__all__ = [
    "CropResize",
    "DA3Backend",
    "DA3ModelSpec",
    "DA3Prediction",
    "DEFAULT_MODEL",
    "DEFAULT_ONNX_DIR",
    "MODEL_SPECS",
    "OnnxRuntimeDA3Backend",
    "TritonDA3Backend",
    "center_crop_resize",
    "create_backend",
    "get_model_spec",
    "list_model_names",
]
