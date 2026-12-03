from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s]
    q = np.asarray(q)
    return q / np.linalg.norm(q)


def save_tum_trajectory(path: str | Path, poses_c2w: Dict[int, np.ndarray]) -> None:
    """TUM format, one line per frame: `frame_index tx ty tz qx qy qz qw` (camera-to-world)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for frame_id in sorted(poses_c2w):
            pose = poses_c2w[frame_id]
            t = pose[:3, 3]
            q = rotmat_to_quat_xyzw(pose[:3, :3])
            f.write(f"{frame_id} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")


def plot_trajectories(
    path: str | Path,
    trajectories: Dict[str, Dict[int, np.ndarray]],
    reference: Optional[Dict[int, np.ndarray]] = None,
    title: str = "",
) -> None:
    """Top-down plot on the two axes with the largest reference (or first trajectory) extent."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    base = reference if reference else next(iter(trajectories.values()), {})
    if not base:
        return
    centers = np.stack([p[:3, 3] for p in base.values()])
    axes = np.argsort(np.ptp(centers, axis=0))[::-1][:2]
    labels = "xyz"

    fig, ax = plt.subplots(figsize=(8, 8))
    if reference:
        ref = np.stack([reference[i][:3, 3] for i in sorted(reference)])
        ax.plot(ref[:, axes[0]], ref[:, axes[1]], "k--", linewidth=2, label="reference")
    for name, traj in trajectories.items():
        if not traj:
            continue
        pts = np.stack([traj[i][:3, 3] for i in sorted(traj)])
        ax.plot(pts[:, axes[0]], pts[:, axes[1]], linewidth=1.2, label=name)
    ax.set_xlabel(labels[axes[0]])
    ax.set_ylabel(labels[axes[1]])
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
