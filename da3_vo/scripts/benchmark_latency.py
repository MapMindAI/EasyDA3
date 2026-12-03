"""Time DA3 inference per model, without running VO.

Each model gets `--warmup` untimed calls, then `--repeats` timed calls on the same N real frames.
Use it to compare compute cost across backends, e.g. CPU only:

    python da3_vo/scripts/benchmark_latency.py --backend onnxruntime --ort-providers CPUExecutionProvider \
        --image-dir /data/seq/images/front --output output_da3_vo_latency/cpu.json

Per model it reports latency per call (N frames) and the VO cost per new frame with window overlap 1
(latency / (N - 1)), which is what a sliding-window SequentialDA3VO pays per input frame.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python da3_vo/<dir>/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.backends import create_backend
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import get_model_spec, list_model_names
from da3_vo.scripts.cli_common import add_backend_args

logger = get_logger(__name__)


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["all"], help=f"'all' or any of {list_model_names()}")
    parser.add_argument("--image-dir", required=True, help="Folder with at least 10 sequential images")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--ort-providers",
        nargs="+",
        default=None,
        help="onnxruntime providers, e.g. CPUExecutionProvider (default: CUDA if available, else CPU)",
    )
    parser.add_argument("--output", default="output_da3_vo_latency/latency.json")
    add_backend_args(parser)
    args = parser.parse_args()

    models = list_model_names() if args.models == ["all"] else args.models
    paths = sorted(p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    images = [cv2.imread(str(p)) for p in paths[:10]]

    rows = []
    for name in models:
        spec = get_model_spec(name)
        try:
            frames = [
                center_crop_resize(img, spec.input_width, spec.input_height)[0] for img in images[: spec.num_frames]
            ]
            if args.backend == "onnxruntime":
                kwargs = {"intra_op_num_threads": args.ort_threads, "providers": args.ort_providers}
                if args.onnx_dir:
                    kwargs["onnx_dir"] = args.onnx_dir
                backend = create_backend("onnxruntime", spec, **kwargs)
            else:
                backend = create_backend(
                    "triton", spec, triton_url=args.triton_url, manage_model=not args.no_triton_load
                )

            with backend:
                for _ in range(args.warmup):
                    backend.infer(frames)
                times = []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    backend.infer(frames)
                    times.append((time.perf_counter() - start) * 1000.0)
        except Exception as exc:  # e.g. GPU out of memory: record and continue
            logger.error("%s failed: %s", name, str(exc).splitlines()[0][:300])
            rows.append({"model": name, "num_frames_per_window": spec.num_frames, "error": str(exc)[:1000]})
            continue

        lat = np.asarray(times)
        row = {
            "model": name,
            "num_frames_per_window": spec.num_frames,
            "latency_ms_mean": float(lat.mean()),
            "latency_ms_std": float(lat.std()),
            "latency_ms_min": float(lat.min()),
            "ms_per_input_frame": float(lat.mean() / spec.num_frames),
            "vo_ms_per_new_frame_overlap1": float(lat.mean() / (spec.num_frames - 1)),
        }
        rows.append(row)
        logger.info(
            "%s: %.0f ± %.0f ms / call, %.0f ms per VO frame",
            name,
            row["latency_ms_mean"],
            row["latency_ms_std"],
            row["vo_ms_per_new_frame_overlap1"],
        )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "backend": args.backend,
        "ort_providers": args.ort_providers,
        "ort_threads": args.ort_threads,
        "cpu": cpu_name(),
        "cpu_count": os.cpu_count(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": rows}, f, indent=2)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
