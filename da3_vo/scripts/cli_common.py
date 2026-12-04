"""Argument parsing shared by run_vo.py and benchmark.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import os
from typing import List

if __package__ in (None, ""):  # allow `python da3_vo/<dir>/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from da3_vo.evaluation.datasets import SequenceData, load_colmap_sequence, load_image_folder
from da3_vo.model.backends import DA3Backend, create_backend
from da3_vo.model.specs import DA3ModelSpec


def add_backend_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("backend")
    group.add_argument("--backend", choices=["triton", "onnxruntime", "rdk_bpu"], default="triton")
    group.add_argument(
        "--bpu-dir", default=None, help="Directory with the compiled <model>_bpu.bin files (rdk_bpu backend)"
    )
    group.add_argument("--triton-url", default="localhost:8001", help="Triton gRPC address")
    group.add_argument(
        "--no-triton-load",
        action="store_true",
        help="Do not load/unload the model on the Triton server (server not in explicit model-control mode)",
    )
    group.add_argument("--onnx-dir", default=None, help="Directory with the DA3 .onnx files (onnxruntime backend)")
    group.add_argument("--ort-threads", type=int, default=0, help="onnxruntime intra-op threads (0 = default)")
    group.add_argument(
        "--ort-providers",
        nargs="+",
        default=None,
        help="onnxruntime providers, e.g. CPUExecutionProvider (default: CUDA if available, else CPU)",
    )


def make_backend(args: argparse.Namespace, spec: DA3ModelSpec) -> DA3Backend:
    if args.backend == "triton":
        return create_backend("triton", spec, triton_url=args.triton_url, manage_model=not args.no_triton_load)
    if args.backend == "rdk_bpu":
        if not args.bpu_dir:
            raise ValueError("--backend rdk_bpu needs --bpu-dir")
        return create_backend("rdk_bpu", spec, bpu_dir=args.bpu_dir)
    kwargs = {"intra_op_num_threads": args.ort_threads, "providers": args.ort_providers}
    if args.onnx_dir:
        kwargs["onnx_dir"] = args.onnx_dir
    return create_backend("onnxruntime", spec, **kwargs)


def add_sequence_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("input sequence")
    group.add_argument("--image-dir", action="append", default=[], help="Folder of sequential images (no reference)")
    group.add_argument("--image-glob", default="*", help="Glob inside --image-dir")
    group.add_argument(
        "--colmap-root",
        action="append",
        default=[],
        help="COLMAP session with images/ and sparse/0; poses are used as reference. Repeatable.",
    )
    group.add_argument("--colmap-sparse-subdir", default="sparse/0")
    group.add_argument("--colmap-images-subdir", default="images")
    group.add_argument(
        "--colmap-prefix", default="", help="Only COLMAP images whose name starts with this, e.g. front/"
    )
    group.add_argument("--start", type=int, default=0, help="First frame index")
    group.add_argument("--step", type=int, default=1, help="Use every step-th frame")
    group.add_argument("--max-frames", type=int, default=0, help="0 = all")


def load_sequences(args: argparse.Namespace) -> List[SequenceData]:
    max_frames = args.max_frames or None
    sequences = []
    for root in args.colmap_root:
        sequences.append(
            load_colmap_sequence(
                image_dir=os.path.join(root, args.colmap_images_subdir),
                sparse_dir=os.path.join(root, args.colmap_sparse_subdir),
                prefix=args.colmap_prefix,
                start=args.start,
                step=args.step,
                max_frames=max_frames,
                name=f"{os.path.basename(os.path.normpath(root))}_{args.colmap_prefix.strip('/') or 'all'}",
            )
        )
    for image_dir in args.image_dir:
        sequences.append(
            load_image_folder(image_dir, args.image_glob, start=args.start, step=args.step, max_frames=max_frames)
        )
    if not sequences:
        raise SystemExit("Give at least one --colmap-root or --image-dir")
    return sequences
