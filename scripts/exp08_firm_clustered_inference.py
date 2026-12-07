"""HC3 and firm-clustered inference using saved out-of-fold predictions."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]


def compare_fit(Y, D, groups, yhat=None, dhat=None, X=None):
    if X is None:
        response = np.asarray(Y, float) - np.asarray(yhat, float)
        treatment = np.asarray(D, float) - np.asarray(dhat, float)
        design = sm.add_constant(pd.DataFrame({"t_res": treatment}), has_constant="add")
        key = "t_res"
    else:
        response = np.asarray(Y, float)
        design = sm.add_constant(pd.DataFrame(np.column_stack([D.reshape(-1, 1), X]),
            columns=["treatment"] + [f"x_{j}" for j in range(X.shape[1])]), has_constant="add")
        key = "treatment"
    model = sm.OLS(response, design)
    hc3 = model.fit(cov_type="HC3")
    cluster = model.fit(cov_type="cluster", cov_kwds={"groups": np.asarray(groups),
                        "use_correction": True}, use_t=False)
    row = {"n": len(Y), "firms": len(np.unique(groups)), "estimate": float(hc3.params[key])}
    for label, result in [("hc3", hc3), ("cluster", cluster)]:
        row.update({label+"_se": float(result.bse[key]), label+"_p": float(result.pvalues[key]),
                    label+"_ci_low": float(result.conf_int().loc[key, 0]),
                    label+"_ci_high": float(result.conf_int().loc[key, 1])})
    return row


def validate_predictions(predictions, Y, folds):
    if len(predictions) != len(Y) or not np.array_equal(predictions.outer_fold, folds):
        raise ValueError("Saved prediction rows do not match the reconstructed fold order.")
    if not np.isfinite(predictions[["y_hat_oof", "t_hat_oof"]].to_numpy()).all():
        raise ValueError("Nonfinite out-of-fold predictions.")


def main():
    import exp04_treatment_margin_decomposition as margins

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--margin-output", type=Path, default=ROOT/"outputs/exp04_treatment_margin_decomposition")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"outputs/exp08_firm_clustered_inference")
    parser.add_argument("--write-bootstrap-reference", action="store_true",
                        help="Save the local Table 9 and 11 reference files alongside clustered_results.csv.")
    args = parser.parse_args()
    cfg = margins.Config()
    raw = margins.load_raw_panel(cfg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for specification in ["baseline_continuous", "extensive_margin", "intensive_margin"]:
        frame, _ = margins.margin_design(raw, cfg, specification)
        bundle = margins.prepare_dataset(frame, cfg)
        ordered = margins.ordered_from_bundle(bundle)
        Y, D = bundle["y_all"], bundle["t_all"]
        groups = ordered.stkcd.to_numpy()
        folds = np.zeros(len(Y), dtype=int)
        for fold, (_, test) in enumerate(KFold(3, shuffle=True, random_state=42).split(Y), 1):
            folds[test] = fold
        if args.write_bootstrap_reference:
            ordered[["stkcd", "year", "anchor_key"]].to_csv(
                args.output_dir / f"{specification}_ordered_keys.csv", index=False,
            )
        if specification == "baseline_continuous":
            rows.append({"specification": specification, "method": "OLS",
                         **compare_fit(Y, D, groups, X=bundle["x_all"])})
        for method, folder in [("Raw-X DML", "raw_x"), ("BROL-DML", "brol_ft_sinkhorn")]:
            run_dir = args.margin_output / "runs" / specification / folder
            if folder == "brol_ft_sinkhorn" and not run_dir.is_dir():
                run_dir = run_dir.with_name("ft_sinkhorn")
            path = run_dir / "oof_nuisance.csv"
            predictions = pd.read_csv(path)
            validate_predictions(predictions, Y, folds)
            if args.write_bootstrap_reference:
                shutil.copyfile(path, args.output_dir / f"{specification}_{folder}_oof.csv")
                if folder == "brol_ft_sinkhorn":
                    shutil.copyfile(run_dir / "fold_audit.csv",
                                    args.output_dir / f"{specification}_{folder}_fold_audit.csv")
            result = compare_fit(Y, D, groups, predictions.y_hat_oof, predictions.t_hat_oof)
            rows.append({"specification": specification, "method": method, **result})
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir/"clustered_results.csv", index=False)
    if args.write_bootstrap_reference:
        shutil.copyfile(args.margin_output / "run_protocol.json", args.output_dir / "run_protocol.json")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
