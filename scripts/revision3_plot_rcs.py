"""Plot Figure 4 with pointwise firm-clustered intervals from saved RCS residuals."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.api as sm

from _support.rcs_basis import restricted_cubic_spline_basis


ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / "outputs/exp05_orthogonal_rcs_dose_response/dose_response/seed42_orthogonal_rcs"
TERMS = ["rcs_linear_std", "rcs_nonlinear_1", "rcs_nonlinear_2"]


def estimate_intervals(run_dir):
    oof = pd.read_csv(run_dir / "oof_orthogonal_rcs_data.csv")
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["rcs"]
    raw_curve = pd.read_csv(run_dir / "figure_source_data.csv")
    curve = raw_curve.rename(columns={
        "reference_treatment": "baseline_treatment",
        "v1_linear_reference": "linear_comparator",
    })
    dose = oof["treatment"]
    np.testing.assert_array_equal(oof["row_id"], np.arange(len(oof)))
    if oof[["stkcd", "year"]].isna().any().any() or oof.duplicated(["stkcd", "year"]).any():
        raise ValueError("Expected unique and nonmissing firm-year keys.")
    center = config["calibration_center_median"]
    scale = config["calibration_scale_iqr"]
    knots = config["knots_standardized"]
    np.testing.assert_allclose(
        restricted_cubic_spline_basis((dose - center) / scale, knots),
        oof[[f"basis__{term}" for term in TERMS]],
        rtol=0, atol=1e-10,
    )
    design = oof[[f"basis_residual__{term}" for term in TERMS]].set_axis(TERMS, axis=1)
    model = sm.OLS(oof["outcome_residual"], sm.add_constant(design, has_constant="add"))
    clustered = model.fit(cov_type="cluster", cov_kwds={
        "groups": oof["stkcd"], "use_correction": True, "df_correction": True,
    }, use_t=False)
    wald = clustered.f_test("rcs_nonlinear_1 = 0, rcs_nonlinear_2 = 0")
    median = curve["baseline_treatment"].iat[0]
    basis = restricted_cubic_spline_basis((curve["treatment"] - center) / scale, knots)
    reference = restricted_cubic_spline_basis([(median - center) / scale], knots)
    contrasts = np.column_stack([np.zeros(len(curve)), basis - reference])
    np.testing.assert_allclose(contrasts @ clustered.params, curve["relative_effect"], rtol=0, atol=1e-10)
    hc3 = model.fit(cov_type="HC3")
    np.testing.assert_allclose(hc3.t_test(contrasts, use_t=False).conf_int(),
                               curve[["ci_low", "ci_high"]], rtol=0, atol=1e-10)
    point_tests = clustered.t_test(contrasts, use_t=False)
    curve[["ci_firm_cluster_low", "ci_firm_cluster_high"]] = point_tests.conf_int()
    curve["std_err_firm_cluster"] = point_tests.sd
    lower_positive_support = dose[dose.gt(0)].quantile(0.01)
    curve["display_component"] = np.where(
        curve["treatment"].eq(0), "zero-dose point",
        np.where(curve["treatment"].ge(lower_positive_support), "positive-dose curve",
                 "sparse-support interpolation omitted"),
    )
    return curve, dose, {
        "observations": len(oof), "firms": int(oof["stkcd"].nunique()),
        "wald_F": float(wald.fvalue), "wald_p": float(wald.pvalue),
        "wald_df_num": int(wald.df_num), "wald_df_denom": int(wald.df_denom),
    }


def plot(curve, dose, wald_p, output_dir):
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 7, "axes.labelsize": 7.2,
        "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    positive = curve.loc[curve["display_component"].eq("positive-dose curve")]
    zero, = curve.loc[curve["display_component"].eq("zero-dose point")].to_dict("records")
    gap_end = positive["treatment"].min()
    median = curve["baseline_treatment"].iat[0]
    low, high = curve["treatment"].agg(["min", "max"])
    navy, band, neutral = "#2B5C85", "#A9C9DF", "#747474"
    fig = plt.figure(figsize=(3.54, 2.72))
    layout = fig.add_gridspec(2, 1, height_ratios=[4.25, 1], hspace=0.06)
    ax = fig.add_subplot(layout[0])
    dist = fig.add_subplot(layout[1], sharex=ax)
    for panel in (ax, dist):
        panel.axvspan(0.15, gap_end, color="#F4F5F6", zorder=0)
        panel.axvline(median, color="#8A8A8A", linewidth=0.7, linestyle=":")

    ax.fill_between(positive["treatment"], positive["ci_firm_cluster_low"], positive["ci_firm_cluster_high"],
                    color=band, alpha=0.55, linewidth=0, zorder=1)
    ax.plot(positive["treatment"], positive["relative_effect"], color=navy, linewidth=1.8,
            solid_capstyle="round", zorder=3)
    point = zero["relative_effect"]
    error = [[point - zero["ci_firm_cluster_low"]], [zero["ci_firm_cluster_high"] - point]]
    ax.errorbar(0, point, yerr=error, fmt="o", markersize=3.8, color=navy, elinewidth=0.9, capsize=2, zorder=4)
    dash = (0, (4, 2))
    ax.plot(curve["treatment"], curve["linear_comparator"], color=neutral, linewidth=1, linestyle=dash, zorder=2)
    ax.axhline(0, color="#262626", linewidth=0.65, alpha=0.8)
    ax.legend(handles=[
        Line2D([0], [0], color=navy, linewidth=1.8, label="RCS (firm-clustered 95% CI)"),
        Line2D([0], [0], color=neutral, linewidth=1, linestyle=dash, label="Linear"),
    ], loc="upper left", ncol=2, handlelength=2.2, columnspacing=1.25, borderaxespad=0.45)
    ax.text(0.025, 0.865, f"Firm-clustered Wald p = {wald_p:.4f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=6.2, color="#333333")
    ax.set(xlim=(low - 0.22, high), ylabel="Outcome change\n(relative to median dose)")
    ax.tick_params(axis="x", labelbottom=False)
    ax.grid(axis="y", color="#E8EAEC", linewidth=0.5)
    ax.set_axisbelow(True)

    counts, edges = np.histogram(dose, bins=np.linspace(low, high, 33))
    show = counts > 0
    dist.bar(edges[:-1][show], counts[show], width=np.diff(edges)[show], align="edge",
             color="#BFC6CC", edgecolor="white", linewidth=0.25, zorder=1)
    dist.set_yscale("log", nonpositive="clip")
    dist.set_ylabel("Count\n(log)", labelpad=5)
    dist.tick_params(axis="y", labelleft=False, length=0)
    dist.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.19, right=0.985, top=0.985, bottom=0.10)
    stem = output_dir / "figure4_firm_clustered"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/revision3_figure4_cluster_band")
    options = parser.parse_args()
    curve, dose, verification = estimate_intervals(options.run_dir)
    options.output_dir.mkdir(parents=True, exist_ok=True)
    plot(curve, dose, verification["wald_p"], options.output_dir)
    curve.to_csv(options.output_dir / "curve_with_cluster_intervals.csv", index=False)
    payload = json.dumps(verification, indent=2) + "\n"
    (options.output_dir / "verification.json").write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
