"""Sequential image sources for DA3 VO, optionally with reference poses.

- image folder: sorted images, no reference poses.
- COLMAP sequence: images whose COLMAP names share a prefix (e.g. one camera of a rig, `front/`), sorted by
  name, with COLMAP camera-to-world poses as reference.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SequenceData:
    name: str
    image_paths: List[str]
    ref_c2w: Optional[Dict[int, np.ndarray]] = None  # keyed by index into image_paths

    def __len__(self) -> int:
        return len(self.image_paths)


def _subsample(items: list, start: int, step: int, max_frames: Optional[int]) -> list:
    items = items[start :: max(1, step)]
    if max_frames is not None and max_frames > 0:
        items = items[:max_frames]
    return items


def load_image_folder(
    image_dir: str,
    pattern: str = "*",
    start: int = 0,
    step: int = 1,
    max_frames: Optional[int] = None,
) -> SequenceData:
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    paths = sorted(p for p in glob.glob(os.path.join(image_dir, pattern)) if p.lower().endswith(exts))
    if not paths:
        raise FileNotFoundError(f"No images matching {pattern} in {image_dir}")
    return SequenceData(name=Path(image_dir).name, image_paths=_subsample(paths, start, step, max_frames))


def load_colmap_sequence(
    image_dir: str,
    sparse_dir: str,
    prefix: str = "",
    start: int = 0,
    step: int = 1,
    max_frames: Optional[int] = None,
    name: Optional[str] = None,
) -> SequenceData:
    """Images registered in a COLMAP model whose name starts with `prefix`, with their c2w poses."""

    sys.path.insert(0, str(REPO_ROOT / "da3_mvs"))
    try:
        from colmap_loader import get_extrinsics_matrix, read_images_binary, read_images_text
    finally:
        sys.path.pop(0)

    sparse = Path(sparse_dir)
    if (sparse / "images.bin").is_file():
        images = read_images_binary(str(sparse / "images.bin"))
    elif (sparse / "images.txt").is_file():
        images = read_images_text(str(sparse / "images.txt"))
    else:
        raise FileNotFoundError(f"No images.bin / images.txt in {sparse_dir}")

    selected = sorted((img for img in images.values() if img.name.startswith(prefix)), key=lambda img: img.name)
    selected = _subsample(selected, start, step, max_frames)
    if not selected:
        raise ValueError(f"No COLMAP images with prefix '{prefix}' in {sparse_dir}")

    image_paths = []
    ref_c2w = {}
    for idx, img in enumerate(selected):
        path = os.path.join(image_dir, img.name)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        image_paths.append(path)
        ref_c2w[idx] = np.linalg.inv(get_extrinsics_matrix(img))

    seq_name = name or f"{Path(image_dir).parent.name}_{prefix.strip('/') or 'all'}"
    return SequenceData(name=seq_name, image_paths=image_paths, ref_c2w=ref_c2w)
