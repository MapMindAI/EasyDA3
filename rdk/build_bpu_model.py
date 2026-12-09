"""Compile a prepared DA3 ONNX (prepare_onnx.py) into an RDK X5 BPU model with hb_mapper makertbin.

    python rdk/build_bpu_model.py --onnx output/da3_rdk/da3_small_5_bpu.onnx \
        --calibration output/da3_rdk/calibration --output-dir output/da3_rdk/build_da3_small_5

Writes <output-dir>/config.yaml and runs it with run_hb_mapper.py in the D-Robotics OpenExplorer image; the
model lands in <output-dir>/out/<onnx stem>.bin. See rdk/README.md for build time and memory notes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):  # allow `python rdk/build_bpu_model.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.logging_utils import configure_logging, get_logger
from rdk.onnx_rewrite import ATTENTION_MATMUL, ATTENTION_SPLIT_OUTPUT_TYPES

logger = get_logger(__name__)

TOOLCHAIN_IMAGE = "openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8"
# Nodes run in int16 on the BPU (the rest is int8). Softmax would otherwise run on the CPU; int8 LayerNorm, residual
# adds, layer scales, GELU and attention scaling broke poses, focal and depth (see rdk/README.md).
INT16_NAME_PARTS = (
    "LayerNormalization_",
    "/Add",
    "/ls1/Mul",
    "/ls2/Mul",
    "/mlp/act/Gelu_",
    "/attn/Mul",
)


def make_config(onnx_path: Path) -> str:
    import onnx

    model = onnx.load(str(onnx_path), load_external_data=False)
    model_input = model.graph.input[0]
    shape = "x".join(str(d.dim_value) for d in model_input.type.tensor_type.shape.dim)
    output_types = {}
    for node in model.graph.node:
        split_suffix = node.name.rpartition(ATTENTION_MATMUL)[2]
        if split_suffix in ATTENTION_SPLIT_OUTPUT_TYPES:
            output_types[node.name] = ATTENTION_SPLIT_OUTPUT_TYPES[split_suffix]
        elif node.op_type == "Softmax" or any(part in node.name for part in INT16_NAME_PARTS):
            output_types[node.name] = "int16"
    int16_nodes = ",\n".join(
        f"    \"{name}\": {{'ON': 'BPU', 'InputType': 'int16', 'OutputType': '{output_type}'}}"
        for name, output_type in output_types.items()
    )
    return f"""model_parameters:
  onnx_model: '/work/model/{onnx_path.name}'
  march: 'bayes-e'
  working_dir: 'out'
  output_model_file_prefix: '{onnx_path.stem}'
  node_info: {{
{int16_nodes}
  }}

input_parameters:
  input_name: '{model_input.name}'
  input_type_rt: 'featuremap'
  input_type_train: 'featuremap'
  input_layout_train: 'NCHW'
  input_layout_rt: 'NCHW'
  input_shape: '{shape}'
  norm_type: 'no_preprocess'

calibration_parameters:
  cal_data_dir: '/work/calibration'
  cal_data_type: 'float32'
  calibration_type: 'max'
  optimization: 'asymmetric'

compiler_parameters:
  jobs: 8
  compile_mode: 'latency'
  optimize_level: 'O3'
"""


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", required=True, help="output of prepare_onnx.py")
    parser.add_argument("--calibration", required=True, help="output of prepare_calibration.py")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    onnx_path = Path(args.onnx).resolve()
    calibration = Path(args.calibration).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(make_config(onnx_path))

    # the image's torch is only importable as root; hand the outputs back afterwards
    script = (
        "python3 /work/rdk/run_hb_mapper.py makertbin --model-type onnx --config config.yaml; status=$?; "
        f"chown -R {os.getuid()}:{os.getgid()} /work/output; exit $status"
    )
    command = [
        "docker", "run", "--rm",
        "-v", f"{Path(__file__).resolve().parent}:/work/rdk:ro",
        "-v", f"{onnx_path.parent}:/work/model:ro",
        "-v", f"{calibration}:/work/calibration:ro",
        "-v", f"{output_dir}:/work/output",
        "-w", "/work/output",
        TOOLCHAIN_IMAGE, "bash", "-c", script,
    ]  # fmt: skip
    logger.info("running hb_mapper makertbin in %s (about 5 h)", TOOLCHAIN_IMAGE)
    subprocess.run(command, check=True)
    logger.info("wrote %s", output_dir / "out" / f"{onnx_path.stem}.bin")


if __name__ == "__main__":
    main()
