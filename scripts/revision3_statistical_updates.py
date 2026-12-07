"""Recompute the third-round inference from the archived panel and OOF fits."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from sklearn.model_selection import KFold

from exp08_firm_clustered_inference import compare_fit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.data_utils import prepare_dataset

OUTPUTS = ROOT / "outputs"
DEST = OUTPUTS / "revision3_statistical_updates"
ABLATION = OUTPUTS / "exp02_empirical_core_ablation_full_crossfit"
RCS = OUTPUTS / "exp05_orthogonal_rcs_dose_response/02_dose_response/v1_seed42_orthogonal_rcs"
PUBLIC_RCS = OUTPUTS / "exp05_orthogonal_rcs_dose_response/dose_response/seed42_orthogonal_rcs"
PLACEBO = OUTPUTS / "exp06_within_year_permutation_placebo_100rep"
ROUND2 = OUTPUTS / "revision2_m2_cluster_inference"
KEYS = ["stkcd", "year"]
ARCHIVED_FIELDS = {
    "estimate": "estimate",
    "hc3_se": "std_err",
    "hc3_p": "p_value",
    "hc3_ci_low": "ci_low",
    "hc3_ci_high": "ci_high",
}
BASELINE_LABELS = {"ols": "OLS", "raw_x": "Raw-X DML", "ft_sinkhorn": "BROL-DML"}


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


def ablation_results(bundle, panel, folds, baseline):
    archived = pd.read_csv(ABLATION / "core_spec_effects.csv").set_index("spec_id")
    y, d, groups = bundle["y_all"], bundle["t_all"], panel["stkcd"]
    raw_x_preds = OUTPUTS / "exp04_treatment_margin_decomposition/runs/baseline_continuous/raw_x/oof_nuisance.csv"

    rows = []
    for spec, old in archived.iterrows():
        if spec == "ols":
            result = compare_fit(y, d, groups, X=bundle["x_all"])
        else:
            path = raw_x_preds if spec == "raw_x" else ABLATION / f"oof_nuisance_{spec}.csv"
            predictions = pd.read_csv(path)
            np.testing.assert_array_equal(predictions["outer_fold"], folds)
            assert np.isfinite(predictions[["y_hat_oof", "t_hat_oof"]]).all().all(), spec
            result = compare_fit(y, d, groups, predictions["y_hat_oof"], predictions["t_hat_oof"])

        for field, archived_field in ARCHIVED_FIELDS.items():
            close(result[field], old[archived_field])
        assert result["n"] == old["nobs"]
        if spec in BASELINE_LABELS:
            old_baseline = baseline.loc[BASELINE_LABELS[spec]]
            for field in result:
                close(result[field], old_baseline[field])
        rows.append({"spec_id": spec, "model": old["model"], **result})
    return pd.DataFrame(rows)


def rcs_wald_results(bundle, panel, folds):
    residuals = pd.read_csv(RCS / "oof_orthogonal_rcs_data.csv")
    np.testing.assert_array_equal(residuals["row_id"], np.arange(len(panel)))
    np.testing.assert_array_equal(residuals[KEYS], panel[KEYS])
    np.testing.assert_array_equal(residuals["outer_fold"], folds)
    close(residuals["outcome"], bundle["y_all"])
    close(residuals["treatment"], bundle["t_all"])

    basis = ["rcs_linear_std", "rcs_nonlinear_1", "rcs_nonlinear_2"]
    design = residuals[[f"basis_residual__{term}" for term in basis]].set_axis(basis, axis=1)
    for term in basis:
        close(design[term], residuals[f"basis__{term}"] - residuals[f"basis_hat_oof__{term}"])
    close(residuals["outcome_residual"], residuals["outcome"] - residuals["outcome_hat_oof"])
    model = sm.OLS(residuals["outcome_residual"], sm.add_constant(design, has_constant="add"))

    hc3 = model.fit(cov_type="HC3")
    cluster = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": panel["stkcd"], "use_correction": True, "df_correction": True},
        use_t=False,
    )
    archived = pd.read_csv(RCS / "rcs_orthogonal_coefficients.csv").set_index("term")
    close(hc3.params, archived.loc[hc3.params.index, "estimate"])
    close(hc3.bse, archived.loc[hc3.params.index, "std_err_hc3"])
    close(cluster.params, hc3.params)

    groups = panel["stkcd"].nunique()
    original_test = pd.read_csv(RCS / "joint_nonlinearity_test.csv").iloc[0]
    rows = []
    for label, fit in [("HC3", hc3), ("Firm-clustered", cluster)]:
        test = fit.f_test("rcs_nonlinear_1 = 0, rcs_nonlinear_2 = 0")
        expected_df = original_test["df_denom"] if label == "HC3" else groups - 1
        assert test.df_denom == expected_df and test.df_num == 2
        rows.append(
            {
                "covariance": label,
                "n": len(panel),
                "firms": groups,
                "f_statistic": float(test.fvalue),
                "df_num": int(test.df_num),
                "df_denom": int(test.df_denom),
                "p_value": float(test.pvalue),
            }
        )
    close(rows[0]["f_statistic"], original_test["statistic"])
    close(rows[0]["p_value"], original_test["p_value"])
    return pd.DataFrame(rows)


def economic_magnitudes(config, bundle, panel, baseline):
    raw_outcome = pd.read_excel(
        config.innovation_path, sheet_name="panel", usecols=KEYS + [config.outcome]
    ).drop_duplicates(KEYS)
    raw_log = panel[KEYS].merge(raw_outcome, on=KEYS, validate="one_to_one", how="left")[config.outcome]
    assert raw_log.notna().all()
    baseline_count = int(round(np.expm1(raw_log.median())))
    assert baseline_count > 0
    np.testing.assert_allclose(np.expm1(raw_log.median()), baseline_count, rtol=0, atol=1e-4)
    log_baseline = np.log1p(baseline_count)
    np.testing.assert_allclose(np.median(bundle["y_all"]), log_baseline, rtol=0, atol=1e-6)

    treatment = bundle["t_all"].astype(float)
    q1, q3 = np.quantile(treatment, [0.25, 0.75])
    sd, iqr = np.std(treatment, ddof=1), q3 - q1
    assert (round(sd, 3), round(iqr, 3)) == (4.538, 0.988)
    columns = ["estimate", "cluster_ci_low", "cluster_ci_high"]
    rows = []
    for name, model in baseline.iterrows():
        for label, step in [("1 SD", sd), ("IQR", iqr)]:
            delta = model[columns].to_numpy(dtype=float) * step
            assert bundle["y_all"].min() < (log_baseline + delta).min()
            assert (log_baseline + delta).max() < bundle["y_all"].max()
            percent_one_plus = 100 * np.expm1(delta)
            percent_count = percent_one_plus * (1 + 1 / baseline_count)
            rows.append(
                {
                    "model": name,
                    "contrast": label,
                    "fsa_step": step,
                    "log_difference": delta[0],
                    "log_cluster_ci_low": delta[1],
                    "log_cluster_ci_high": delta[2],
                    "pct_one_plus_patents": percent_one_plus[0],
                    "pct_one_plus_cluster_ci_low": percent_one_plus[1],
                    "pct_one_plus_cluster_ci_high": percent_one_plus[2],
                    "reference_patent_count": baseline_count,
                    "pct_patents_at_reference": percent_count[0],
                    "pct_patents_cluster_ci_low": percent_count[1],
                    "pct_patents_cluster_ci_high": percent_count[2],
                }
            )
    return pd.DataFrame(rows)


def placebo_baseline(baseline):
    original = pd.read_csv(PLACEBO / "runs/base_ft_sinkhorn/effect.csv").iloc[0]
    brol = baseline.loc["BROL-DML"]
    for field, archived_field in ARCHIVED_FIELDS.items():
        close(brol[field], original[archived_field])
    draws = pd.read_csv(PLACEBO / "placebo_draws.csv")
    assert len(draws) == 100 and draws["rep"].is_unique
    assert draws["permuted_within_year"].all() and draws["representation_retrained"].all()
    assert np.isfinite(draws["estimate"]).all() and draws["nobs"].eq(brol["n"]).all()
    estimates = draws["estimate"]
    placebo_sd = estimates.std(ddof=1)
    observed = brol["estimate"]
    upper_p = (1 + int((estimates >= observed).sum())) / (len(draws) + 1)
    absolute_p = (1 + int((estimates.abs() >= abs(observed)).sum())) / (len(draws) + 1)
    assert (round(placebo_sd, 4), round(upper_p, 4), round(absolute_p, 4)) == (0.0016, 0.0297, 0.0297)
    return brol.to_frame().T.reset_index(names="model"), {
        "n_permutations": len(draws),
        "placebo_sd": placebo_sd,
        "firm_cluster_se": brol["cluster_se"],
        "sd_to_cluster_se_ratio": placebo_sd / brol["cluster_se"],
        "upper_tail_permutation_p": upper_p,
        "absolute_permutation_p": absolute_p,
    }


def main():
    global RCS, ROUND2, DEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rcs-dir", type=Path, default=RCS if RCS.is_dir() else PUBLIC_RCS)
    parser.add_argument("--reference-dir", type=Path, default=ROUND2)
    parser.add_argument("--output-dir", type=Path, default=DEST)
    options = parser.parse_args()
    RCS, ROUND2, DEST = options.rcs_dir, options.reference_dir, options.output_dir
    config = Config()
    original_hashes = json.loads((RCS / "run_config.json").read_text(encoding="utf-8"))["input_hashes"]
    for key, path in [("search", config.search_path), ("innovation", config.innovation_path)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == original_hashes[f"{key}_data_sha256"]

    bundle = prepare_dataset(config)
    panel = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]], ignore_index=True)
    assert not panel[KEYS].isna().any().any() and not panel.duplicated(KEYS).any()
    frozen_keys = pd.read_csv(ROUND2 / "baseline_continuous_ordered_keys.csv")
    np.testing.assert_array_equal(panel[KEYS], frozen_keys[KEYS])
    folds = np.zeros(len(panel), dtype=int)
    for index, (_, holdout) in enumerate(KFold(3, shuffle=True, random_state=42).split(panel), 1):
        folds[holdout] = index

    baseline = (
        pd.read_csv(ROUND2 / "clustered_results.csv").drop(columns="table", errors="ignore")
        .query("specification == 'baseline_continuous'")
        .set_index("method")
        .loc[list(BASELINE_LABELS.values())]
        .drop(columns="specification")
    )
    ablation = ablation_results(bundle, panel, folds, baseline)
    wald = rcs_wald_results(bundle, panel, folds)
    magnitudes = economic_magnitudes(config, bundle, panel, baseline)
    placebo, permutation = placebo_baseline(baseline)
    manifest = {
        "observation_count": len(panel),
        "firm_count": int(panel["stkcd"].nunique()),
        "input_sha256": {key: value for key, value in original_hashes.items() if key.endswith("_data_sha256")},
        "checks": [
            "Raw workbook hashes and frozen firm-year order match",
            "OOF fold assignments match for all DML runs and the spline",
            "Original HC3 results and previously reported baseline clustering reproduced",
            "Placebo draw summaries reproduced from archived simulations",
        ],
        "covariance": "One-way clustering on firm, with finite-sample covariance correction",
        "coefficient_reference": "Normal",
        "clustered_wald_reference": "F with two numerator df and firm count minus one denominator df",
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "statsmodels": statsmodels.__version__},
    }

    DEST.mkdir(parents=True, exist_ok=True)
    ablation.to_csv(DEST / "table5_ablation.csv", index=False)
    wald.to_csv(DEST / "section6_2_rcs_wald.csv", index=False)
    magnitudes.to_csv(DEST / "table10_economic_magnitudes.csv", index=False)
    placebo.to_csv(DEST / "table12_panel_a.csv", index=False)
    pd.DataFrame([permutation]).to_csv(DEST / "section6_3_placebo_check.csv", index=False)
    (DEST / "verification.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(ablation[["spec_id", "estimate", "cluster_se", "cluster_p", "cluster_ci_low", "cluster_ci_high"]].to_string(index=False))
    print(wald.to_string(index=False))
    print(magnitudes[["model", "contrast", "pct_patents_at_reference",
                      "pct_patents_cluster_ci_low", "pct_patents_cluster_ci_high"]].to_string(index=False))
    print(permutation)


if __name__ == "__main__":
    main()
