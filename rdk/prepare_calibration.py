"""Write calibration windows for hb_mapper: N consecutive frames, stacked as float32 raw [1, 3N, H, W] files.

    python rdk/prepare_calibration.py --model da3_small_5 --output output/da3_rdk/calibration \
        --image-dir /data/seq_a/images/front --image-dir /data/seq_b/images/front --windows-per-dir 10

Frames are preprocessed exactly as `da3_vo` does at run time (center crop to the model aspect, resize, RGB / 255).
Use sequences that are not in your evaluation set.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):  # allow `python rdk/prepare_calibration.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.evaluation.datasets import load_image_folder
from da3_vo.logging_utils import configure_logging, get_logger
from da3_vo.model.preprocess import center_crop_resize
from da3_vo.model.specs import get_model_spec, list_model_names

logger = get_logger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="da3_small_5", help=f"one of {list_model_names()}")
    parser.add_argument("--image-dir", action="append", required=True, help="folder of sequential images (repeatable)")
    parser.add_argument("--windows-per-dir", type=int, default=10)
    parser.add_argument("--step", type=int, default=2, help="frame step inside a window (match your VO --step)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    spec = get_model_spec(args.model)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    span = (spec.num_frames - 1) * args.step + 1
    count = 0
    for image_dir in args.image_dir:
        paths = load_image_folder(image_dir).image_paths
        if len(paths) < span:
            logger.warning("%s: too few images (%d), skipped", image_dir, len(paths))
            continue
        for start in sorted(set(np.linspace(0, len(paths) - span, args.windows_per_dir).astype(int).tolist())):
            frames = [
                center_crop_resize(cv2.imread(p), spec.input_width, spec.input_height)[0]
                for p in paths[start : start + span : args.step]
            ]
            np.stack(frames).tofile(out / f"{count:03d}.bin")  # raw [N, 3, H, W] == [1, 3N, H, W] float32
            count += 1
    logger.info("wrote %d calibration windows to %s", count, out)


if __name__ == "__main__":
    main()
