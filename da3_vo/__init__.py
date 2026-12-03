"""DA3-only visual odometry.

Subpackages:
    model       DA3 ONNX model registry, inference backends (Triton / onnxruntime), preprocessing
    vo          DA3VOBase and VO implementations (SequentialDA3VO)
    evaluation  sequences with reference poses, metrics, trajectory output
    scripts     CLIs: run_vo.py, benchmark.py, benchmark_latency.py
    triton      Triton model repository + server script
"""

from __future__ import annotations

from .model import (
    DEFAULT_MODEL,
    MODEL_SPECS,
    DA3Backend,
    DA3ModelSpec,
    DA3Prediction,
    OnnxRuntimeDA3Backend,
    TritonDA3Backend,
    create_backend,
    get_model_spec,
    list_model_names,
)
from .vo import DA3VOBase, SequentialDA3VO, VOFrame, VOStepResult, WindowAlignment, WindowRecord

__all__ = [
    "DA3Backend",
    "DA3ModelSpec",
    "DA3Prediction",
    "DA3VOBase",
    "DEFAULT_MODEL",
    "MODEL_SPECS",
    "OnnxRuntimeDA3Backend",
    "SequentialDA3VO",
    "TritonDA3Backend",
    "VOFrame",
    "VOStepResult",
    "WindowAlignment",
    "WindowRecord",
    "create_backend",
    "get_model_spec",
    "list_model_names",
]
