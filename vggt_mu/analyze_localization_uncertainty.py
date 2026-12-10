"""How well VGGT-μ's confidence and covariance of the query pose predict its localization error.

Reads the per-query JSON files of `benchmark_localization.py` and checks the query pose against the ground truth,
with single-edge and multi-edge covariances and, as its confidence, the highest selected query-edge confidence. Each check also runs on
the queries above the solver's confidence threshold, and the whitened-error plot shows only those. Writes
summary.json, summary.md and the figures to --output-dir.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from scipy.special import logit  # noqa: E402
from scipy.stats import chi2, spearmanr  # noqa: E402

try:
    from .logging_utils import configure_logging, get_logger
except ImportError:
    from logging_utils import configure_logging, get_logger

logger = get_logger(__name__)

SOLVER_CONFIDENCE = 0.9  # as in benchmark_localization.py, which pulls in torch
CONFIDENT = f"conf > {SOLVER_CONFIDENCE:g}"
CONFIDENCE_BINS = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0]
COVERAGE_LEVELS = [0.6827, 0.95, 0.99]
CENTRE, ROTATION = slice(0, 3), slice(3, 6)
BLOCKS = {"pose": (slice(0, 6), 6), "centre": (CENTRE, 3), "rotation": (ROTATION, 3)}
WHITENED_LIMIT = 6.0
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT_SECONDARY, GRID = "#666666", "#e6e6e6"
ERROR_COLORMAP = LinearSegmentedColormap.from_list(
    "blue_ramp", ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
)


def pose_error_vector(estimate_c2w: np.ndarray, gt_c2w: np.ndarray) -> np.ndarray:
    """(n, 6) [delta_p (m), delta_theta (rad, map axes)]: gt centre = p + delta_p, gt rotation = Exp(delta_theta) R,
    the map-pose error of the covariances (benchmark_localization.py)."""
    delta_p = gt_c2w[:, :3, 3] - estimate_c2w[:, :3, 3]
    delta_theta = Rotation.from_matrix(gt_c2w[:, :3, :3] @ estimate_c2w[:, :3, :3].swapaxes(1, 2)).as_rotvec()
    return np.concatenate([delta_p, delta_theta], 1)


def error_magnitudes(error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(translation m, rotation degrees)."""
    return np.linalg.norm(error[:, CENTRE], axis=1), np.degrees(np.linalg.norm(error[:, ROTATION], axis=1))


def predicted_sigma(covariance: np.ndarray, block: slice) -> np.ndarray:
    return np.sqrt(np.trace(covariance[:, block, block], axis1=1, axis2=2))


def load_estimates(results_dir: Path) -> dict[str, np.ndarray]:
    """Load localization errors, single/multi-edge covariances and selected-edge confidence."""
    paths = sorted(results_dir.glob("*/*.json"))
    if not paths:
        raise ValueError(f"No per-query JSON files found under {results_dir}")
    with ThreadPoolExecutor(16) as pool:
        texts = list(pool.map(Path.read_text, paths))
    query_poses, ground_truth, single_covariance, multi_covariance, confidence = [], [], [], [], []
    for text in texts:
        outputs = json.loads(text)
        query = outputs["query_index"]
        query_poses.append(outputs["query_c2w"])
        ground_truth.append(outputs["gt_c2w"])
        multi_covariance.append(outputs.get("query_covariance_multi", outputs["query_covariance"]))
        single_covariance.append(outputs.get("query_covariance_single", outputs.get("query_covariance_multi", outputs["query_covariance"])))
        if "query_covariance_edge_confidence" in outputs:
            confidence.append(max(outputs["query_covariance_edge_confidence"]))
        else:
            matrix = np.asarray(outputs["relative_confidence"])
            confidence.append(max(np.max(np.delete(matrix[:, query], query)), np.max(np.delete(matrix[query], query))))
    estimate = np.asarray(query_poses)
    truth = np.asarray(ground_truth)
    covariance_multi = np.asarray(multi_covariance)
    return {
        "error": pose_error_vector(estimate, truth),
        "covariance": covariance_multi,
        "covariance_single": np.asarray(single_covariance),
        "covariance_multi": covariance_multi,
        "confidence": np.asarray(confidence),
    }


def calibration_factors(estimates: dict[str, np.ndarray]) -> dict[str, float]:
    """Robust per-block scale factors; estimate on confident queries when available."""
    mask = estimates["confidence"] > SOLVER_CONFIDENCE
    if not mask.any():
        mask = np.ones(len(estimates["error"]), dtype=bool)
    error = estimates["error"][mask]
    covariance = estimates["covariance_multi"][mask]
    centre_nis = mahalanobis_squared(error, covariance, CENTRE)
    rotation_nis = mahalanobis_squared(error, covariance, ROTATION)
    return {
        "centre": float(np.median(centre_nis) / chi2.median(3)),
        "rotation": float(np.median(rotation_nis) / chi2.median(3)),
    }


def apply_calibration(covariance: np.ndarray, factors: dict[str, float]) -> np.ndarray:
    scale = np.diag([np.sqrt(factors["centre"])] * 3 + [np.sqrt(factors["rotation"])] * 3)
    return scale @ covariance @ scale.T


def covariance_view(estimates: dict[str, np.ndarray], method: str) -> dict[str, np.ndarray]:
    covariance = {
        "single": estimates["covariance_single"],
        "multi": estimates["covariance_multi"],
        "calibrated": estimates["covariance_calibrated"],
    }[method]
    return {"error": estimates["error"], "confidence": estimates["confidence"], "covariance": covariance}

def subsets(estimates: dict[str, np.ndarray]) -> dict[str, dict[str, np.ndarray]]:
    selected = estimates["confidence"] > SOLVER_CONFIDENCE
    return {"all": estimates, CONFIDENT: {key: values[selected] for key, values in estimates.items()}}


def mahalanobis_squared(error: np.ndarray, covariance: np.ndarray, block: slice) -> np.ndarray:
    error, covariance = error[:, block], covariance[:, block, block]
    return np.einsum("ni,ni->n", error, np.linalg.solve(covariance, error[..., None])[..., 0])


def whiten(error: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Sigma^-1/2 e with the symmetric square root, so the axes stay close to the map axes."""
    values, vectors = np.linalg.eigh(covariance)
    inverse_root = vectors @ (vectors.swapaxes(-1, -2) / np.sqrt(values)[..., None])
    return np.einsum("nij,nj->ni", inverse_root, error)


def coverage(estimates: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    result = {}
    for name, (block, dof) in BLOCKS.items():
        squared = mahalanobis_squared(estimates["error"], estimates["covariance"], block)
        result[name] = {
            "median_squared_over_expected": float(np.median(squared) / chi2.median(dof)),
            **{f"within_{level:g}": float(np.mean(squared < chi2.ppf(level, dof))) for level in COVERAGE_LEVELS},
        }
    return result


def summarize(estimates: dict[str, np.ndarray]) -> dict:
    error, covariance, confidence = estimates["error"], estimates["covariance"], estimates["confidence"]
    translation_m, rotation_deg = error_magnitudes(error)
    bins = np.digitize(confidence, CONFIDENCE_BINS[1:-1])
    confidence_bins = []
    for index, (low, high) in enumerate(zip(CONFIDENCE_BINS[:-1], CONFIDENCE_BINS[1:])):
        selected = bins == index
        if not selected.any():
            continue
        centre_squared = mahalanobis_squared(error[selected], covariance[selected], CENTRE)
        confidence_bins.append(
            {
                "confidence": [low, high],
                "count": int(selected.sum()),
                "median_translation_m": float(np.median(translation_m[selected])),
                "median_rotation_deg": float(np.median(rotation_deg[selected])),
                "within_0.25m_2deg": float(np.mean((translation_m[selected] < 0.25) & (rotation_deg[selected] < 2))),
                "median_predicted_sigma_m": float(np.median(predicted_sigma(covariance[selected], CENTRE))),
                "centre_within_0.95": float(np.mean(centre_squared < chi2.ppf(0.95, 3))),
            }
        )
    summary = {"count": len(error)}
    for name, magnitude, block in (("translation", translation_m, CENTRE), ("rotation", rotation_deg, ROTATION)):
        summary[f"spearman_confidence_vs_{name}"] = float(spearmanr(confidence, magnitude).statistic)
        summary[f"spearman_predicted_vs_{name}"] = float(
            spearmanr(predicted_sigma(covariance, block), magnitude).statistic
        )
    summary["confidence_bins"] = confidence_bins
    summary["coverage"] = {subset: coverage(selected) for subset, selected in subsets(covariance_view(estimates, "multi")).items()}
    summary["covariance_comparison"] = {
        method: {
            subset: coverage(selected)
            for subset, selected in subsets(covariance_view(estimates, method)).items()
        }
        for method in ("single", "multi", "calibrated")
    }
    summary["calibration_factors"] = estimates["calibration_factors"]
    summary["calibration_source"] = estimates["calibration_source"]
    return summary

def markdown(summary: dict) -> str:
    lines = [
        f"{summary['count']} queries; confidence is the maximum confidence of the selected query edges.",
        f"Calibration source: {summary['calibration_source']}.",
        "",
        "## Empirical covariance calibration factors",
        "",
        "| Centre scale | Rotation scale |",
        "| ---: | ---: |",
        f"| {summary['calibration_factors']['centre']:.3f} | {summary['calibration_factors']['rotation']:.3f} |",
        "",
        "The calibrated covariance applies these block scales to the multi-edge covariance. In-sample factors are diagnostic only; use a held-out sequence for production calibration.",
        "",
        "## Covariance comparison",
        "",
        "| Method | Subset | Block | 68.3% | 95% | 99% | Median NIS / expected |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for method, subsets_result in summary["covariance_comparison"].items():
        for subset, blocks in subsets_result.items():
            for block, values in blocks.items():
                lines.append(
                    f"| {method} | {subset} | {block} | "
                    + " | ".join(f"{100 * values[f'within_{level:g}']:.1f}%" for level in COVERAGE_LEVELS)
                    + f" | {values['median_squared_over_expected']:.2f} |"
                )
    lines += [
        "",
        "## Confidence vs error (Spearman rank correlation; negative = higher confidence, lower error)",
        "",
        "| conf vs t | conf vs r | predicted σ_t vs t | predicted σ_r vs r |",
        "| ---: | ---: | ---: | ---: |",
        "| "
        + " | ".join(
            f"{summary[f'spearman_{source}_vs_{name}']:.2f}"
            for source in ("confidence", "predicted")
            for name in ("translation", "rotation")
        )
        + " |",
        "",
        "## Error by confidence",
        "",
        "| Confidence | Count | Median t (m) | Median r (°) | <0.25 m, 2° | Median predicted σ_t (m) | Centre in 95% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summary["confidence_bins"]:
        low, high = row["confidence"]
        lines.append(
            f"| {low:g}–{high:g} | {row['count']} | {row['median_translation_m']:.3f} | "
            f"{row['median_rotation_deg']:.2f} | {100 * row['within_0.25m_2deg']:.1f}% | "
            f"{row['median_predicted_sigma_m']:.3f} | {100 * row['centre_within_0.95']:.1f}% |"
        )
    return "\n".join(lines) + "\n"

def style(axis: plt.Axes) -> None:
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def save(figure: plt.Figure, title: str, path: Path) -> None:
    figure.suptitle(title, fontsize=12, x=0.01, ha="left")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confidence(estimates: dict[str, np.ndarray], path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ticks = [0.5, 0.9, 0.99, 0.999, 0.9999]
    # Logit spacing separates the confidences that pile up near 1.
    confidence_logit = logit(np.clip(estimates["confidence"], 1e-6, 1 - 1e-6))
    bin_edges = np.quantile(confidence_logit, np.linspace(0, 1, 21))
    selections = [(confidence_logit >= low) & (confidence_logit <= high) for low, high in zip(bin_edges, bin_edges[1:])]
    translation_m, rotation_deg = error_magnitudes(estimates["error"])
    for axis, (label, error) in zip(
        axes, (("translation error (m)", translation_m), ("rotation error (°)", rotation_deg))
    ):
        axis.scatter(confidence_logit, np.maximum(error, 1e-4), s=3, color=BLUE, alpha=0.25, linewidths=0)
        axis.plot(
            [np.median(confidence_logit[selected]) for selected in selections],
            [np.median(error[selected]) for selected in selections],
            color=ORANGE,
            linewidth=2,
            marker="o",
            markersize=4,
            label="median (5% bins)",
        )
        axis.set_yscale("log")
        axis.set_xticks(logit(ticks), [f"{p:g}" for p in ticks])
        axis.set_xlabel("highest map-to-query edge confidence", fontsize=9)
        axis.set_ylabel(label, fontsize=9)
        style(axis)
        axis.legend(fontsize=8, frameon=False)
    save(figure, "VGGT-μ query confidence vs localization error", path)


def plot_calibration(estimates: dict[str, np.ndarray], path: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for axis, (name, (block, dof)) in zip(axes, BLOCKS.items()):
        for method in ("single", "multi", "calibrated"):
            view = covariance_view(estimates, method)
            for subset, selected in subsets(view).items():
                squared = np.sort(mahalanobis_squared(selected["error"], selected["covariance"], block))
                axis.plot(
                    chi2.cdf(squared, dof),
                    np.arange(1, len(squared) + 1) / len(squared),
                    color={"single": BLUE, "multi": ORANGE, "calibrated": AQUA}[method],
                    linewidth=2,
                    linestyle="-" if subset == "all" else "--",
                    label=f"{method}: {subset}",
                )
        axis.plot([0, 1], [0, 1], color=TEXT_SECONDARY, linewidth=1, linestyle="--", label="calibrated")
        axis.set_xlabel(f"chi-squared CDF of e^T Σ^-1 e ({dof} dof)", fontsize=9)
        axis.set_ylabel("fraction of queries", fontsize=9)
        axis.set_title(name, fontsize=10, loc="left")
        axis.set_aspect("equal")
        style(axis)
        axis.legend(fontsize=6, frameon=False, loc="upper left")
    save(figure, "Single-edge, multi-edge and calibrated covariance coverage", path)

def plot_whitened(estimates: dict[str, np.ndarray], path: Path) -> None:
    """Errors whitened by their covariance block, three 2D projections per block, coloured by the raw error. If
    calibrated, chi2.cdf(1, 2) = 39% of the points fall inside the unit circle."""
    figure, axes = plt.subplots(2, 3, figsize=(12, 8.4), constrained_layout=True)
    circle = np.linspace(0, 2 * np.pi, 200)
    radius_95 = np.sqrt(chi2.ppf(0.95, 2))
    limits = (-WHITENED_LIMIT - 0.3, WHITENED_LIMIT + 0.3)
    for row, (name, block, unit, scale) in enumerate(
        (("centre", CENTRE, "m", 1.0), ("rotation", ROTATION, "°", np.degrees(1.0)))
    ):
        magnitude = np.maximum(np.linalg.norm(estimates["error"][:, block], axis=1) * scale, 1e-3)
        order = np.argsort(magnitude)
        whitened = whiten(estimates["error"][order, block], estimates["covariance"][order, block, block])
        norm = LogNorm(*np.quantile(magnitude, [0.02, 0.98]))
        for column, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
            axis = axes[row, column]
            points = whitened[:, [a, b]]
            inside = np.mean(np.linalg.norm(points, axis=1) < 1)
            # Points past the limit are pinned to the border, keeping their direction.
            outside = np.abs(points).max(1) > WHITENED_LIMIT
            points[outside] *= WHITENED_LIMIT / np.abs(points[outside]).max(1, keepdims=True)
            scatter = axis.scatter(
                points[:, 0], points[:, 1], c=magnitude[order], cmap=ERROR_COLORMAP, norm=norm, s=4, linewidths=0
            )
            axis.plot(np.cos(circle), np.sin(circle), color=ORANGE, linewidth=2, label="1σ")
            axis.plot(radius_95 * np.cos(circle), radius_95 * np.sin(circle), color=AQUA, linewidth=2, label="95%")
            axis.set(xlim=limits, ylim=limits, aspect="equal")
            axis.set_xlabel(f"whitened {'xyz'[a]}", fontsize=9)
            axis.set_ylabel(f"whitened {'xyz'[b]}", fontsize=9)
            axis.set_title(
                f"{name} {'xyz'[a]}{'xyz'[b]}: {100 * inside:.0f}% in 1σ ({100 * chi2.cdf(1, 2):.0f}% if "
                f"calibrated), {100 * outside.mean():.0f}% pinned",
                fontsize=9,
                loc="left",
            )
            style(axis)
            if column == 0:
                axis.legend(fontsize=8, frameon=False, loc="upper left")
        figure.colorbar(scatter, ax=axes[row], shrink=0.8, label=f"{name} error ({unit})")
    save(
        figure,
        f"Ground truth in the calibrated multi-edge covariance, {CONFIDENT}: error whitened by Σ^-1/2",
        path,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path, help="Output folder of benchmark_localization.py")
    parser.add_argument("--calibration-results-dir", type=Path, help="Optional held-out calibration run")
    parser.add_argument("--output-dir", type=Path, default=Path("output/vggt_mu_localization_uncertainty"))
    args = parser.parse_args()
    configure_logging()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    estimates = load_estimates(args.results_dir)
    if args.calibration_results_dir:
        calibration_data = load_estimates(args.calibration_results_dir)
        factors = calibration_factors(calibration_data)
        estimates["calibration_source"] = f"held-out calibration run: {args.calibration_results_dir}"
    else:
        factors = calibration_factors(estimates)
        estimates["calibration_source"] = "in-sample diagnostic; use --calibration-results-dir for held-out calibration"
    estimates["calibration_factors"] = factors
    estimates["covariance_calibrated"] = apply_calibration(estimates["covariance_multi"], factors)
    estimates["covariance"] = estimates["covariance_multi"]
    summary = summarize(estimates)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    (args.output_dir / "summary.md").write_text(markdown(summary))
    plot_confidence(estimates, args.output_dir / "confidence_vs_error.png")
    plot_calibration(estimates, args.output_dir / "covariance_comparison.png")
    plot_whitened(covariance_view(estimates, "calibrated"), args.output_dir / "whitened_error_calibrated.png")
    logger.info("Wrote covariance comparison to %s", args.output_dir)

if __name__ == "__main__":
    main()
