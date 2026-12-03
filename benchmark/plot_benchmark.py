"""Charts for the DA3 VO benchmark (static PNGs for docs / wiki).

    python benchmark/plot_benchmark.py \
        --results output_da3_vo_benchmark/results.json output_da3_vo_benchmark_base10_cpu/results.json \
        --latency output_da3_vo_latency/gpu.json output_da3_vo_latency/cpu.json \
        --output-dir output_da3_vo_charts

Writes:
  da3_vo_accuracy.png  one panel per metric (no shared axis): bar = mean over sequences, dots = each sequence
  da3_vo_latency.png   inference time per VO frame for each latency file (e.g. GPU vs CPU)
  da3_vo_profile_components.png   share of time per model component (profile_components.py), per device
  da3_vo_profile_attention.png    per-block attention step cost, self vs cross-frame attention
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

if __package__ in (None, ""):  # allow `python benchmark/<script>.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from da3_vo.model.specs import list_model_names

# Reference categorical palette (validated: CVD and normal-vision separation pass); text in text inks.
SERIES = ["#257de0", "#f47230"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

ACCURACY_PANELS = [
    ("window", "rot_err_median_deg", "Adjacent-frame rotation error", "degrees (lower is better)", "{:.2f}°"),
    (
        "window",
        "trans_dir_err_median_deg",
        "Adjacent-frame translation-direction error",
        "degrees (lower is better)",
        "{:.1f}°",
    ),
    ("trajectory", "ate_rmse_percent", "Trajectory error (ATE)", "% of path length (lower is better)", "{:.1f}%"),
]


def _style_axis(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_rows(paths: List[str]) -> List[dict]:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            rows += [r for r in json.load(f)["results"] if "error" not in r]
    return rows


def plot_accuracy(rows: List[dict], out: Path, highlight: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = [m for m in list_model_names() if any(r["model"] == m for r in rows)]
    sequences = sorted({r["sequence"] for r in rows})
    y = np.arange(len(models))[::-1]

    fig, axes = plt.subplots(1, len(ACCURACY_PANELS), figsize=(13, 3.8), sharey=True)
    for ax, (group, key, title, unit, fmt) in zip(axes, ACCURACY_PANELS):
        means = []
        for yi, model in zip(y, models):
            values = [r[group][key] for r in rows if r["model"] == model and r.get(group)]
            mean = float(np.mean(values))
            means.append(mean)
            ax.barh(yi, mean, height=0.55, color=SERIES[0], zorder=2)
            ax.scatter(values, [yi] * len(values), s=14, color="white", edgecolor=TEXT_2, linewidth=0.8, zorder=3)
        xmax = max(r[group][key] for r in rows if r.get(group)) * 1.22
        for yi, mean in zip(y, means):
            ax.text(xmax * 0.995, yi, fmt.format(mean), va="center", ha="right", fontsize=9, color=TEXT)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=10.5, color=TEXT, loc="left", pad=8)
        ax.set_xlabel(unit, fontsize=9, color=TEXT_2)
        _style_axis(ax)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(models, fontsize=10, color=TEXT)
    for label in axes[0].get_yticklabels():
        if label.get_text() == highlight:
            label.set_fontweight("bold")
    fig.text(
        0.01,
        0.01,
        f"Bar = mean over {len(sequences)} sequences; dots = individual sequences. Right-hand numbers = bar values.",
        fontsize=8.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_latency(latency_files: List[str], labels: List[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data: List[Dict[str, dict]] = []
    for path in latency_files:
        with open(path, encoding="utf-8") as f:
            data.append({r["model"]: r for r in json.load(f)["results"] if "error" not in r})

    models = [m for m in list_model_names() if any(m in d for d in data)]
    n = len(data)
    height = 0.8 / n
    y = np.arange(len(models))[::-1]
    xmax = max(r["vo_ms_per_new_frame_overlap1"] for d in data for r in d.values()) * 1.18

    fig, ax = plt.subplots(figsize=(9, 0.75 * len(models) + 1.4))
    for k, (d, label) in enumerate(zip(data, labels)):
        offset = (n - 1) / 2 * height - k * height
        for yi, model in zip(y, models):
            yy = yi + offset
            if model not in d:
                ax.text(xmax * 0.005, yy, f"{label}: not run (out of memory)", va="center", fontsize=8.5, color=TEXT_2)
                continue
            value = d[model]["vo_ms_per_new_frame_overlap1"]
            ax.barh(yy, value, height=height * 0.85, color=SERIES[k % len(SERIES)], zorder=2)
            ax.text(value + xmax * 0.01, yy, f"{value:,.0f} ms", va="center", fontsize=8.5, color=TEXT)

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=10, color=TEXT)
    ax.set_xlim(0, xmax)
    ax.set_xlabel(
        "inference ms per new VO frame (window latency / (N - 1), overlap 1; lower is better)", fontsize=9, color=TEXT_2
    )
    ax.set_title("DA3 inference time per VO frame", fontsize=11, color=TEXT, loc="left", pad=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[k % len(SERIES)]) for k in range(n)]
    ax.legend(handles, labels, loc="upper right", frameon=False, fontsize=9, labelcolor=TEXT)
    _style_axis(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_profile_components(profiles: List[str], labels: List[str], out: Path) -> None:
    """Share of inference time per component, one bar per profile (device)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = []
    for path in profiles:
        with open(path, encoding="utf-8") as f:
            data.append({c["key"]: c for c in json.load(f)["components"]})
    keys = [c["key"] for c in json.load(open(profiles[0], encoding="utf-8"))["components"]]
    keys = [k for k in keys if max(d.get(k, {}).get("percent", 0.0) for d in data) >= 0.05]
    names = {k: data[0][k]["label"] for k in keys}

    n = len(data)
    height = 0.8 / n
    y = np.arange(len(keys))[::-1]
    xmax = max(d[k]["percent"] for d in data for k in keys if k in d) * 1.2

    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(keys) * max(1, n * 0.8) + 1.6))
    for i, (d, label) in enumerate(zip(data, labels)):
        offset = (n - 1) / 2 * height - i * height
        for yi, k in zip(y, keys):
            if k not in d:
                continue
            pct, ms = d[k]["percent"], d[k]["ms"]
            ax.barh(yi + offset, pct, height=height * 0.85, color=SERIES[i % len(SERIES)], zorder=2)
            ax.text(
                pct + xmax * 0.01, yi + offset, f"{pct:.1f}%  ({ms:,.0f} ms)", va="center", fontsize=8.5, color=TEXT
            )
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in keys], fontsize=9.5, color=TEXT)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("share of inference time (%)", fontsize=9, color=TEXT_2)
    ax.set_title(
        "da3_base_5: where the inference time goes (5 frames, 504x280)", fontsize=11, color=TEXT, loc="left", pad=10
    )
    if n > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i % len(SERIES)]) for i in range(n)]
        ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    _style_axis(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_profile_stages(profiles: List[str], labels: List[str], out: Path) -> None:
    """Time per pipeline stage (per image / cross-view / camera head / depth head), one bar per profile."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = []
    for path in profiles:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        data.append(({st["key"]: st for st in d["stages"]}, d.get("first_cross_block", 5)))
    first_cross = data[0][1]
    names = {
        "per_image": f"1. Per image\npatch embedding + blocks 0–{first_cross - 1}",
        "cross_view": f"2. Cross-view\nreference selection + blocks {first_cross}–11",
        "camera_head": "3. Camera head",
        "depth_head": "4. Depth head (DPT)",
    }
    keys = list(names)
    n = len(data)
    height = 0.8 / n
    y = np.arange(len(keys))[::-1]
    xmax = max(d[k]["percent"] for d, _ in data for k in keys) * 1.3

    fig, ax = plt.subplots(figsize=(9.5, 0.75 * len(keys) * max(1, n * 0.8) + 1.6))
    for i, ((d, _), label) in enumerate(zip(data, labels)):
        offset = (n - 1) / 2 * height - i * height
        for yi, k in zip(y, keys):
            pct, ms = d[k]["percent"], d[k]["ms"]
            ax.barh(yi + offset, pct, height=height * 0.85, color=SERIES[i % len(SERIES)], zorder=2)
            ms_txt = f"{ms:,.0f} ms" if ms >= 10 else f"{ms:.1f} ms"
            ax.text(pct + xmax * 0.01, yi + offset, f"{pct:.1f}%  ({ms_txt})", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels([names[k] for k in keys], fontsize=9.5, color=TEXT)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("share of inference time (%)", fontsize=9, color=TEXT_2)
    ax.set_title("da3_base_5: time per stage (5 frames, 504x280)", fontsize=11, color=TEXT, loc="left", pad=10)
    if n > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i % len(SERIES)]) for i in range(n)]
        ax.legend(handles, labels, loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    _style_axis(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def plot_attention_steps(profile: str, out: Path, device: str = "") -> None:
    """Per-block time of each attention step: self-attention vs cross-frame attention."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(profile, encoding="utf-8") as f:
        steps = json.load(f)["attention_steps"]
    kinds = [("self_attention", "Self-attention (within frame)"), ("cross_attention", "Cross-frame attention (global)")]
    labels = [s["label"] for s in steps["self_attention"]["steps"]]
    per_block = {kind: [s["ms"] / max(1, steps[kind]["num_blocks"]) for s in steps[kind]["steps"]] for kind, _ in kinds}

    y = np.arange(len(labels))[::-1]
    height = 0.4
    xmax = max(max(v) for v in per_block.values()) * 1.18
    fig, ax = plt.subplots(figsize=(9.5, 0.6 * len(labels) + 1.6))
    for i, (kind, name) in enumerate(kinds):
        offset = height / 2 - i * height
        for yi, v in zip(y, per_block[kind]):
            ax.barh(yi + offset, v, height=height * 0.85, color=SERIES[i], zorder=2)
            ax.text(v + xmax * 0.01, yi + offset, f"{v:,.1f} ms", va="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("ms per block", fontsize=9, color=TEXT_2)
    n_self, n_cross = steps["self_attention"]["num_blocks"], steps["cross_attention"]["num_blocks"]
    ax.set_title(
        f"da3_base_5 attention cost per block: {n_self} self-attention vs {n_cross} cross-frame blocks"
        f"{chr(10) + device if device else ''}",
        fontsize=11,
        color=TEXT,
        loc="left",
        pad=10,
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=SERIES[i]) for i in range(2)]
    ax.legend(handles, [k[1] for k in kinds], loc="lower right", frameon=False, fontsize=9, labelcolor=TEXT)
    _style_axis(ax)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", default=[], help="benchmark.py results.json files")
    parser.add_argument("--latency", nargs="+", default=[], help="benchmark_latency.py json files")
    parser.add_argument("--latency-labels", nargs="+", default=None, help="Legend label per latency file")
    parser.add_argument("--profiles", nargs="+", default=[], help="profile_components.py json files")
    parser.add_argument("--profile-labels", nargs="+", default=None, help="Legend label per profile file")
    parser.add_argument("--highlight", default="da3_base_5", help="Model name shown in bold")
    parser.add_argument("--output-dir", default="output_da3_vo_charts")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    if args.results:
        plot_accuracy(load_rows(args.results), out_dir / "da3_vo_accuracy.png", highlight=args.highlight)
        print(out_dir / "da3_vo_accuracy.png")
    if args.latency:
        labels = args.latency_labels or [Path(p).stem for p in args.latency]
        plot_latency(args.latency, labels, out_dir / "da3_vo_latency.png")
        print(out_dir / "da3_vo_latency.png")
    if args.profiles:
        labels = args.profile_labels or [Path(p).stem for p in args.profiles]
        plot_profile_components(args.profiles, labels, out_dir / "da3_vo_profile_components.png")
        print(out_dir / "da3_vo_profile_components.png")
        if all("stages" in json.load(open(p, encoding="utf-8")) for p in args.profiles):
            plot_profile_stages(args.profiles, labels, out_dir / "da3_vo_profile_stages.png")
            print(out_dir / "da3_vo_profile_stages.png")
        with_steps = [(p, l) for p, l in zip(args.profiles, labels) if "attention_steps" in json.load(open(p))]
        if with_steps:
            plot_attention_steps(with_steps[0][0], out_dir / "da3_vo_profile_attention.png", device=with_steps[0][1])
            print(out_dir / "da3_vo_profile_attention.png")


if __name__ == "__main__":
    main()
