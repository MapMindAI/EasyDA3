"""Convert a static VGGT-μ ONNX (export_static_onnx.py) to RKNN for the RK3588 NPU, in fp16.

Runs with rknn-toolkit2 on an x86 host (Python 3.8 to 3.12).
"""

import argparse
import sys
from pathlib import Path

from rknn.api import RKNN

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--optimization-level", type=int, default=3, choices=range(4))
    parser.add_argument("--output", type=Path, help="Default: the ONNX path with _fp16.rknn")
    args = parser.parse_args()
    output = args.output or args.onnx.with_name(args.onnx.stem + "_fp16.rknn")

    rknn = RKNN(verbose=False)
    rknn.config(target_platform="rk3588", optimization_level=args.optimization_level)
    if rknn.load_onnx(model=str(args.onnx)) != 0:
        raise RuntimeError(f"rknn could not load {args.onnx}")
    if rknn.build(do_quantization=False) != 0:
        raise RuntimeError("rknn build failed")
    if rknn.export_rknn(str(output)) != 0:
        raise RuntimeError(f"rknn could not write {output}")
    logger.info("Wrote %s", output)


if __name__ == "__main__":
    configure_logging()
    main()
