"""Time a VGGT-μ RKNN model on the RK3588 NPU and check its outputs against make_reference.py's npz.

The npz holds `input/images`, NCHW, and `output/<name>` arrays in the model's output order.

Runs on the board with rknn-toolkit-lite2 and numpy only.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from rknnlite.api import RKNNLite

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.logging_utils import configure_logging, get_logger  # noqa: E402

logger = get_logger(__name__)

CORE_MASKS = {
    "0": RKNNLite.NPU_CORE_0,
    "0_1": RKNNLite.NPU_CORE_0_1,
    "0_1_2": RKNNLite.NPU_CORE_0_1_2,
    "auto": RKNNLite.NPU_CORE_AUTO,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--cores", choices=sorted(CORE_MASKS), default="0_1_2")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--save-outputs", type=Path, help="npz of the NPU outputs of the last run")
    parser.add_argument("--output", type=Path, help="Default: the model path with _cores<cores>.json")
    args = parser.parse_args()
    output = args.output or args.model.with_name(f"{args.model.stem}_cores{args.cores}.json")

    reference = np.load(args.reference)
    images = reference["input/images"]
    output_names = [key[len("output/") :] for key in reference.files if key.startswith("output/")]
    rknn = RKNNLite(verbose=False)
    if rknn.load_rknn(str(args.model)) != 0 or rknn.init_runtime(core_mask=CORE_MASKS[args.cores]) != 0:
        raise RuntimeError(f"could not load {args.model} on the NPU")

    def infer():
        # rknnlite permutes a 4-D NCHW input in place, so every call gets a fresh copy.
        return rknn.inference(inputs=[images.copy()], data_format=["nchw"])

    for _ in range(args.warmup):
        infer()
    times_ms = []
    for _ in range(args.runs):
        start = time.perf_counter()
        outputs = infer()
        times_ms.append((time.perf_counter() - start) * 1000)
    rknn.release()

    npu_outputs = {
        name: np.asarray(value).reshape(reference[f"output/{name}"].shape) for name, value in zip(output_names, outputs)
    }
    errors = {}
    for name, value in npu_outputs.items():
        expected = reference[f"output/{name}"]
        errors[name] = float(np.abs(value - expected).max() / max(np.abs(expected).max(), 1e-6))
    result = {
        "model": args.model.name,
        "cores": args.cores,
        "runs": args.runs,
        "median_ms": float(np.median(times_ms)),
        "min_ms": float(np.min(times_ms)),
        "max_ms": float(np.max(times_ms)),
        "max_error_relative_to_max_abs_reference": errors,
    }
    output.write_text(json.dumps(result, indent=1))
    if args.save_outputs:
        np.savez(args.save_outputs, **npu_outputs)
    logger.info(
        "%s on cores %s: median %.1f ms (min %.1f, max %.1f) over %d runs",
        args.model.name,
        args.cores,
        result["median_ms"],
        result["min_ms"],
        result["max_ms"],
        args.runs,
    )
    for name, error in errors.items():
        logger.info("  %s: max |NPU - onnxruntime| = %.1e of max |reference|", name, error)


if __name__ == "__main__":
    configure_logging()
    main()
