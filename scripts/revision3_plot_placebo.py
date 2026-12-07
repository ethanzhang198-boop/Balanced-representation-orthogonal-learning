from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from PIL import Image
from scipy.stats import gaussian_kde


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "outputs" / "exp06_within_year_permutation_placebo_100rep"
FIGURE_WIDTH_MM = 183.0
FIGURE_HEIGHT_MM = 112.0

def load_and_validate(run_dir: Path) -> tuple[np.ndarray, dict[str, float | int]]:
    draws = pd.read_csv(run_dir / "placebo_draws.csv", float_precision="round_trip")
    summary = pd.read_csv(run_dir / "table13.csv", float_precision="round_trip").iloc[0]
    actual_metadata = json.loads((run_dir / "runs/base_ft_sinkhorn/complete.json").read_text(encoding="utf-8"))

    required_columns = {
        "rep",
        "permutation_seed",
        "permuted_within_year",
        "representation_retrained",
        "spec_id",
        "estimate",
        "nobs",
    }
    missing_columns = sorted(required_columns.difference(draws.columns))
    if missing_columns:
        raise RuntimeError(f"Missing required placebo columns: {missing_columns}")

    estimates = draws["estimate"].to_numpy(dtype=np.float64)
    if len(estimates) != 100:
        raise RuntimeError(f"Expected 100 placebo draws, found {len(estimates)}")
    if draws["rep"].nunique() != 100 or draws["permutation_seed"].nunique() != 100:
        raise RuntimeError("Placebo replicate identifiers or seeds are not unique")
    if not np.isfinite(estimates).all():
        raise RuntimeError("Non-finite placebo estimate detected")
    if not bool(draws["permuted_within_year"].all()):
        raise RuntimeError("At least one draw is not a within-year permutation")
    if not bool(draws["representation_retrained"].all()):
        raise RuntimeError("At least one placebo draw did not refit the full representation pipeline")
    if set(draws["spec_id"].astype(str)) != {"ft_sinkhorn"}:
        raise RuntimeError("Unexpected model specification in placebo draws")
    if set(draws["nobs"].astype(int)) != {35254}:
        raise RuntimeError("Placebo draws do not share the expected analysis sample")

    actual = float(actual_metadata["effect"]["estimate"])

    stats: dict[str, float | int] = {
        "n": int(len(estimates)),
        "actual": actual,
        "mean": float(np.mean(estimates)),
        "std": float(np.std(estimates, ddof=1)),
        "q95": float(np.quantile(estimates, 0.95)),
        "q99": float(np.quantile(estimates, 0.99)),
        "upper_count": int(np.sum(estimates >= actual)),
        "absolute_count": int(np.sum(np.abs(estimates) >= abs(actual))),
    }
    stats["p_upper_plus_one"] = float((stats["upper_count"] + 1) / (stats["n"] + 1))
    stats["p_absolute_plus_one"] = float(
        (stats["absolute_count"] + 1) / (stats["n"] + 1)
    )

    checks = {
        "actual": "actual_ate",
        "mean": "placebo_mean",
        "std": "placebo_std",
        "q95": "placebo_q95",
        "q99": "placebo_q99",
        "p_upper_plus_one": "empirical_p_upper_plus_one",
        "p_absolute_plus_one": "empirical_p_abs_plus_one",
    }
    for calculated_key, stored_key in checks.items():
        if not np.isclose(
            float(stats[calculated_key]),
            float(summary[stored_key]),
            rtol=0.0,
            atol=5e-16,
        ):
            raise RuntimeError(
                f"Stored summary mismatch for {stored_key}: "
                f"calculated={stats[calculated_key]!r}, stored={summary[stored_key]!r}"
            )
    if int(stats["upper_count"]) != int(summary["upper_exceed_count"]):
        raise RuntimeError("Upper-tail exceedance count does not match Table 13")
    if int(stats["absolute_count"]) != int(summary["abs_exceed_count"]):
        raise RuntimeError("Absolute exceedance count does not match Table 13")
    if not bool(summary["full_pipeline_refit_each_draw"]):
        raise RuntimeError("Table 13 does not certify full-pipeline refitting")

    return estimates, stats


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.fallback": None,
            "font.size": 9.0,
            "axes.labelsize": 11.0,
            "axes.linewidth": 0.9,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.minor.size": 2.5,
            "ytick.minor.size": 2.5,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "xtick.minor.width": 0.6,
            "ytick.minor.width": 0.6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def make_figure(estimates: np.ndarray, stats: dict[str, float | int]) -> plt.Figure:
    configure_style()

    histogram_fill = "#DCE6F4"
    density_color = "#607FAD"
    actual_color = "#0B4F9C"
    q95_color = "#777777"
    q99_color = "#E08A24"
    grid_color = "#E2E2E2"

    width_in = FIGURE_WIDTH_MM / 25.4
    height_in = FIGURE_HEIGHT_MM / 25.4
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    fig.subplots_adjust(left=0.115, right=0.975, bottom=0.18, top=0.955)

    # All 100 draws are retained; binning changes only the visual aggregation.
    hist_values, bin_edges, _ = ax.hist(
        estimates,
        bins=16,
        density=True,
        color=histogram_fill,
        edgecolor="white",
        linewidth=0.65,
        alpha=0.96,
        zorder=1,
    )

    x_min = -0.003
    x_max = 0.009
    x_grid = np.linspace(x_min, x_max, 800)
    kde = gaussian_kde(estimates, bw_method="scott")
    density = kde(x_grid)
    ax.plot(x_grid, density, color=density_color, linewidth=2.25, zorder=3)

    density_peak = max(float(np.max(hist_values)), float(np.max(density)))
    y_max = float(np.ceil((density_peak * 1.20) / 50.0) * 50.0)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(0.0, y_max)

    q95 = float(stats["q95"])
    q99 = float(stats["q99"])
    actual = float(stats["actual"])
    dash_pattern = (0, (3.2, 2.2))
    ax.axvline(q95, color=q95_color, linestyle=dash_pattern, linewidth=1.55, zorder=4)
    ax.axvline(q99, color=q99_color, linestyle=dash_pattern, linewidth=1.55, zorder=4)
    ax.axvline(actual, color=actual_color, linewidth=2.5, zorder=5)

    ax.text(
        0.02,
        0.965,
        "100 within-year placebo draws",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color="#666666",
        fontsize=9.2,
    )
    ax.text(
        q95,
        y_max * 0.965,
        "95th",
        ha="right",
        va="top",
        color=q95_color,
        fontsize=9.0,
    )
    ax.text(
        q99,
        y_max * 0.965,
        "99th",
        ha="center",
        va="top",
        color=q99_color,
        fontsize=9.0,
    )

    annotation_box = {
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.84,
        "pad": 1.2,
    }
    ax.text(
        0.77,
        0.77,
        "actual\nBROL-DML",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=actual_color,
        fontsize=9.5,
        fontweight="bold",
        linespacing=0.94,
        bbox=annotation_box,
        zorder=7,
    )
    p_text = (
        f"upper-tail {int(stats['upper_count'])}/{int(stats['n'])}\n"
        f"$p_{{+1}}$ = {float(stats['p_upper_plus_one']):.3f}\n"
        f"absolute {int(stats['absolute_count'])}/{int(stats['n'])}\n"
        f"$p_{{+1}}$ = {float(stats['p_absolute_plus_one']):.3f}"
    )
    ax.text(
        0.77,
        0.59,
        p_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=actual_color,
        fontsize=8.2,
        linespacing=0.92,
        bbox=annotation_box,
        zorder=7,
    )

    ax.set_xlabel("Within-year placebo estimate", labelpad=8.0)
    ax.set_ylabel("Density", labelpad=7.0)
    ax.xaxis.set_major_locator(MultipleLocator(0.002))
    ax.xaxis.set_minor_locator(AutoMinorLocator(4))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.grid(axis="y", which="major", color=grid_color, linewidth=0.75, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_bounds(0.0, y_max)
    ax.spines["bottom"].set_bounds(x_min, x_max)

    return fig


def export_figure(fig: plt.Figure, output_stem: Path) -> None:
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    svg_path = output_stem.with_suffix(".svg")
    pdf_path = output_stem.with_suffix(".pdf")
    png_path = output_stem.with_suffix(".png")
    tiff_path = output_stem.with_suffix(".tiff")

    fig.savefig(svg_path, facecolor="white", transparent=False)
    fig.savefig(pdf_path, facecolor="white", transparent=False)
    fig.savefig(
        png_path,
        dpi=600,
        facecolor="white",
        transparent=False,
        pil_kwargs={"optimize": True},
    )
    fig.savefig(
        tiff_path,
        dpi=600,
        facecolor="white",
        transparent=False,
        pil_kwargs={"compression": "tiff_lzw"},
    )

    # Flatten raster outputs to submission-safe white-background RGB.
    with Image.open(png_path) as image:
        image.convert("RGB").save(png_path, dpi=(600, 600), optimize=True)
    with Image.open(tiff_path) as image:
        image.convert("RGB").save(tiff_path, dpi=(600, 600), compression="tiff_lzw")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the 100-draw placebo figure.")
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output-dir", type=Path)
    options = parser.parse_args()
    mpl.use("Agg")
    mpl.font_manager.findfont("Times New Roman", fallback_to_default=False)
    estimates, stats = load_and_validate(options.run_dir)
    figure = make_figure(estimates, stats)
    output_dir = options.output_dir or options.run_dir / "figure_placebo_100rep_current"
    export_figure(figure, output_dir / "figure_placebo_100rep_current")
    plt.close(figure)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
