"""Fit Table 9 Raw-X DML on the same firm-block resamples as BROL-DML."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
import json
import math
import multiprocessing as mp
from pathlib import Path
import platform
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

import revision3_table9_bootstrap_folds as roles
from revision3_firm_bootstrap import sha, update_manifest, write_json
from revision3_torch_version_check import WORKBOOK_HASHES


pilot = roles.pilot
SEED = 42


def run_draw(draw):
    started = perf_counter()
    samples = pilot.sample_panel(draw).sort_values(roles.SOURCE_ROW, kind="stable")
    bundle = pilot.prepare_dataset(pilot.Config(), df=samples)
    ordered = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]])
    splits = roles.build_splits(ordered[roles.SOURCE_ROW].to_numpy())
    blocks = ordered["bootstrap_block"].to_numpy()
    x, y, d = (np.asarray(bundle[name], dtype=np.float64) for name in ("x_all", "y_all", "t_all"))
    y_hat = np.full(len(y), np.nan)
    d_hat = np.full(len(d), np.nan)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always", ConvergenceWarning)
        for fold, (train, test, _, nuisance_cv) in enumerate(splits):
            settings = dict(cv=nuisance_cv, max_iter=10_000, n_jobs=1)
            outcome = LassoCV(random_state=SEED + fold, **settings).fit(x[train], y[train])
            exposure = LassoCV(random_state=SEED + fold + 100, **settings).fit(x[train], d[train])
            y_hat[test] = outcome.predict(x[test])
            d_hat[test] = exposure.predict(x[test])
    if not np.isfinite(np.column_stack([y_hat, d_hat])).all():
        raise RuntimeError("The Raw-X regressions produced incomplete OOF predictions.")

    design = sm.add_constant(d - d_hat, has_constant="add")
    model = sm.OLS(y - y_hat, design)
    cluster = model.fit(cov_type="cluster", cov_kwds={"groups": blocks, "use_correction": True}, use_t=False)
    result = {
        "draw": draw,
        "rows": len(ordered),
        "drawn_firm_blocks": int(np.unique(blocks).size),
        "distinct_original_firms": int(ordered["stkcd"].nunique()),
        "heldout_rows": [len(test) for _, test, _, _ in splits],
        "original_row_roles_preserved": True,
        "estimate": float(cluster.params[1]),
        "cluster_se": float(cluster.bse[1]),
        "convergence_warnings": sum(issubclass(record.category, ConvergenceWarning) for record in recorded),
        "seconds": perf_counter() - started,
    }
    if draw == 0:
        hc3 = model.fit(cov_type="HC3")
        result.update(hc3_se=float(hc3.bse[1]), hc3_p=float(hc3.pvalues[1]),
                      cluster_p=float(cluster.pvalues[1]), cluster_ci_low=float(cluster.conf_int()[1, 0]),
                      cluster_ci_high=float(cluster.conf_int()[1, 1]))
    return result


def validate_draw(draw, result, brol):
    if (
        result["draw"] != draw
        or not result["original_row_roles_preserved"]
        or not math.isfinite(result["estimate"])
        or not math.isfinite(result["cluster_se"])
        or result["cluster_se"] <= 0
    ):
        raise RuntimeError(f"Invalid Raw-X bootstrap draw {draw}")
    fields = ("rows", "drawn_firm_blocks", "distinct_original_firms", "heldout_rows")
    if any(result[key] != brol[key] for key in fields):
        raise RuntimeError(f"Raw-X and BROL differ in paired sample counts or original roles on draw {draw}")


def baseline_matches(baseline, path):
    table9 = pd.read_csv(path)
    expected = table9.query("specification == 'baseline_continuous' and method == 'Raw-X DML'")
    if len(expected) != 1:
        raise RuntimeError("Expected one archived Raw-X DML Table 9 result.")
    expected = expected.iloc[0]
    fields = ("estimate", "hc3_se", "hc3_p", "cluster_se", "cluster_p", "cluster_ci_low", "cluster_ci_high")
    matched = {key: round(baseline[key], 4 if key.endswith("_p") else 6)
               == round(float(expected[key]), 4 if key.endswith("_p") else 6) for key in fields}
    if not all(matched.values()):
        raise RuntimeError(f"Raw-X DML baseline disagrees with Table 9: {matched}")
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brol-results", type=Path, required=True)
    parser.add_argument("--table9-results", type=Path, required=True)
    parser.add_argument("--raw-x-oof", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")

    brol_manifest = json.loads((args.brol_results / "manifest.json").read_text())
    brol_summary = json.loads((args.brol_results / "summary_0299.json").read_text())
    draws = 299
    if (
        brol_manifest["draws"] != draws
        or brol_summary["completed_draws"] != draws
        or not all(brol_summary["table9_verification"]["agrees_at_manuscript_precision"].values())
        or brol_manifest["draw_seed_base"] != pilot.DRAW_SEED
        or brol_manifest["model_seed"] != SEED
        or brol_manifest["source_sha256"][Path(roles.__file__).name] != sha(Path(roles.__file__))
        or brol_manifest["source_sha256"][Path(pilot.__file__).name] != sha(Path(pilot.__file__))
    ):
        raise RuntimeError("BROL reference must use the same verified sample generation and Table 9 roles.")

    env = brol_manifest["environment"]
    packages = {"numpy":"numpy", "pandas":"pandas", "scipy":"scipy", "sklearn":"scikit-learn",
                "statsmodels":"statsmodels", "openpyxl":"openpyxl"}
    if (platform.python_version() != env["python"]
            or any(version(package) != env[key] for key,package in packages.items())):
        raise RuntimeError("Raw-X DML numerical dependencies differ from the verified BROL environment.")

    started = perf_counter()
    config = pilot.Config()
    hashes = {name:sha(getattr(config, name)) for name in WORKBOOK_HASHES}
    if hashes != WORKBOOK_HASHES:
        raise RuntimeError("The Raw-X workbooks differ from the verified Table 9 inputs.")
    model_args = json.loads(pilot.CONFIG_FILE.read_text())["args"]
    panel = pilot.load_panel(config).reset_index(drop=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "analysis": "Raw-X DML continuous coefficient, firm-pairs bootstrap-t",
        "draws": draws,
        "draw_seed_base": pilot.DRAW_SEED,
        "model_seed": SEED,
        "brol_manifest_sha256": sha(args.brol_results/"manifest.json"),
        "raw_x_reference_predictions_sha256": sha(args.raw_x_oof),
        "table9_results_sha256": sha(args.table9_results),
        "source_sha256": {
            path.name: sha(path) for path in [Path(__file__),Path(roles.__file__),Path(pilot.__file__)]
        },
        "software": {key:env[key] for key in ["python",*packages]},
        "data_sha256": hashes,
        "splits_and_preprocessing": [brol_manifest[key] for key in ("outer_and_inner_splits","preprocessing")],
    }
    update_manifest(output/"manifest.json",manifest)
    roles.start_worker(panel, model_args)
    roles.verify_reference_roles(args.raw_x_oof)

    reference_counts = {}
    for index in range(draws+1):
        path = args.brol_results / ("baseline.json" if index == 0 else f"draw_{index:04d}.json")
        reference_counts[index] = json.loads(path.read_text())
    baseline_path = output/"baseline.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else run_draw(0)
    validate_draw(0, baseline, reference_counts[0])
    baseline["table9_agrees_at_manuscript_precision"] = baseline_matches(baseline,args.table9_results)
    write_json(baseline_path,baseline)
    print("RAW_X_BASELINE_READY",json.dumps(baseline),flush=True)

    completed = {}
    missing = []
    for index in range(1,draws+1):
        path=output/f"draw_{index:04d}.json"
        if path.exists():
            result=json.loads(path.read_text())
            validate_draw(index,result,reference_counts[index])
            completed[index]=result
        else:
            missing.append(index)
    if missing:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=roles.start_worker,initargs=(panel,model_args)) as pool:
            for offset in range(0,len(missing),args.workers):
                tasks={pool.submit(run_draw,i):i for i in missing[offset:offset+args.workers]}
                for future in as_completed(tasks):
                    index=tasks[future]
                    result=future.result()
                    validate_draw(index,result,reference_counts[index])
                    write_json(output/f"draw_{index:04d}.json",result)
                    completed[index]=result
                    print(f"RAW_X_PROGRESS {len(completed)}/{draws} draw={index} seconds={result['seconds']:.2f}",flush=True)

    results=pd.DataFrame(completed.values()).sort_values("draw")
    theta,se=baseline["estimate"],baseline["cluster_se"]
    results["bootstrap_t"]=(results["estimate"]-theta)/results["cluster_se"]
    low,high=np.quantile(results["bootstrap_t"],[.025,.975])
    interval=[theta-high*se,theta-low*se]
    results.to_csv(output/"draws.csv",index=False)
    summary={
        "completed_draws":len(results),"workers":args.workers,"wall_seconds":perf_counter()-started,
        "table9_point_estimate":theta,"table9_cluster_se":se,"table9_cluster_p":baseline["cluster_p"],
        "bootstrap_estimate_sd":results["estimate"].std(ddof=1),"bootstrap_t_ci_95":interval,
        "draws_with_convergence_warnings":int((results["convergence_warnings"]>0).sum()),
    }
    write_json(output/"summary_0299.json",summary)
    print("RAW_X_BOOTSTRAP_COMPLETE",json.dumps(summary),flush=True)


if __name__ == "__main__":
    main()
