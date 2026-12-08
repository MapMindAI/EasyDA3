"""Registry of the DA3 ONNX models: the ones shipped in the EasyTensorRT submodule, plus re-exports at other sizes
(da3_vo/scripts/export_onnx.py, written to output_da3_onnx/).

Each exported model has a fixed number of input frames N and a fixed input size, baked into the ONNX graph:
    image:      [1, N, 3, H, W]  float32 RGB in [0, 1]
    depth:      [1, N, H, W]
    depth_conf: [1, N, H, W]
    intrinsics: [1, N, 3, 3]     at the H x W model resolution
    extrinsics: [1, N, 3, 4]     world-to-camera, in the frame of the window
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[2]
EASY_TENSORRT_DIR = REPO_ROOT / "third_party" / "EasyTensorRT"
DEFAULT_ONNX_DIR = EASY_TENSORRT_DIR / "model_repository" / "depthanything3_onnx" / "1"
EXPORTED_ONNX_DIR = REPO_ROOT / "output_da3_onnx"


@dataclass(frozen=True)
class DA3ModelSpec:
    name: str  # e.g. "da3_base_5"
    variant: str  # "small" or "base"
    num_frames: int
    input_width: int = 504
    input_height: int = 280
    onnx_dir: Path = DEFAULT_ONNX_DIR

    @property
    def onnx_filename(self) -> str:
        return f"da3_{self.variant}_{self.num_frames}_{self.input_width}x{self.input_height}.onnx"

    def onnx_path(self, onnx_dir: str | Path | None = None) -> Path:
        return Path(onnx_dir or self.onnx_dir) / self.onnx_filename

    def bpu_path(self, bpu_dir: str | Path) -> Path:
        """RDK X5 BPU model built by rdk/build_bpu_model.py."""
        return Path(bpu_dir) / f"{self.name}_bpu.bin"

    @property
    def triton_model_name(self) -> str:
        return self.name


MODEL_SPECS: Dict[str, DA3ModelSpec] = {
    spec.name: spec
    for spec in [
        DA3ModelSpec("da3_small_2", "small", 2),
        DA3ModelSpec("da3_small_5", "small", 5),
        DA3ModelSpec("da3_small_5_448x252", "small", 5, 448, 252, EXPORTED_ONNX_DIR),
        DA3ModelSpec("da3_small_10", "small", 10),
        DA3ModelSpec("da3_base_5", "base", 5),
        DA3ModelSpec("da3_base_10", "base", 10),
    ]
}

DEFAULT_MODEL = "da3_base_5"


def get_model_spec(name: str) -> DA3ModelSpec:
    if name not in MODEL_SPECS:
        valid = ", ".join(MODEL_SPECS)
        raise ValueError(f"Unknown DA3 model '{name}'. Expected one of: {valid}")
    return MODEL_SPECS[name]


def list_model_names() -> List[str]:
    return list(MODEL_SPECS)
