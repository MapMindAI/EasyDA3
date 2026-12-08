"""Generate a Triton model repository that serves every DA3 ONNX variant under its own name.

EasyTensorRT's own repository serves one DA3 variant at a time (`depthanything3_onnx`, picked by
`default_model_filename`). For VO and benchmarking we want all variants side by side, so this script writes

    <output>/<model_name>/config.pbtxt
    <output>/<model_name>/1/<onnx file>  -> relative symlink into third_party/EasyTensorRT or output_da3_onnx

The symlinks are relative, so the repository works inside Docker as long as the whole EasyDA3 checkout is
mounted (run_triton_server.sh mounts it at /repo).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python da3_vo/<dir>/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from da3_vo.model.specs import MODEL_SPECS, DA3ModelSpec


DEFAULT_OUTPUT = Path(__file__).resolve().parent / "model_repository"

CONFIG_TEMPLATE = """name: "{name}"
platform: "onnxruntime_onnx"
max_batch_size: 0

input [
  {{
    name: "image"
    data_type: TYPE_FP32
    dims: [ 1, {n}, 3, {h}, {w} ]
  }}
]

output [
  {{
    name: "depth"
    data_type: TYPE_FP32
    dims: [ 1, {n}, {h}, {w} ]
  }},
  {{
    name: "depth_conf"
    data_type: TYPE_FP32
    dims: [ 1, {n}, {h}, {w} ]
  }},
  {{
    name: "intrinsics"
    data_type: TYPE_FP32
    dims: [ 1, {n}, 3, 3 ]
  }},
  {{
    name: "extrinsics"
    data_type: TYPE_FP32
    dims: [ 1, {n}, 3, 4 ]
  }}
]

instance_group [
  {{
    kind: {kind}
    count: 1
  }}
]

default_model_filename: "{filename}"
"""


def write_model(spec: DA3ModelSpec, output_dir: Path, onnx_dir: Path | None, kind: str) -> Path:
    model_dir = output_dir / spec.triton_model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)

    (model_dir / "config.pbtxt").write_text(
        CONFIG_TEMPLATE.format(
            name=spec.triton_model_name,
            n=spec.num_frames,
            h=spec.input_height,
            w=spec.input_width,
            kind=kind,
            filename=spec.onnx_filename,
        )
    )

    link = version_dir / spec.onnx_filename
    target = os.path.relpath(spec.onnx_path(onnx_dir), version_dir)
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(target)
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--onnx-dir", type=Path, default=None, help="Default: each model's own folder")
    parser.add_argument("--cpu", action="store_true", help="Use KIND_CPU instances instead of KIND_GPU")
    args = parser.parse_args()

    kind = "KIND_CPU" if args.cpu else "KIND_GPU"
    for spec in MODEL_SPECS.values():
        if not spec.onnx_path(args.onnx_dir).is_file():
            print(f"skip {spec.name}: {spec.onnx_path(args.onnx_dir)} missing")
            continue
        print(f"wrote {write_model(spec, args.output, args.onnx_dir, kind)}")


if __name__ == "__main__":
    main()
