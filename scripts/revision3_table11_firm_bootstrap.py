"""Reproduce Table 11 and bootstrap its four margin estimates by firm."""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import perf_counter
from types import ModuleType
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV

import revision3_firm_bootstrap_timing as pilot
import revision3_table9_bootstrap_folds as roles
from revision3_firm_bootstrap import sha, write_json


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs/revision3_table11_firm_bootstrap_299"
REFERENCE = WORK / "reference"
SOURCE = ROOT / "scripts/exp04_treatment_margin_decomposition.py"
STAGES = (
    ("extensive_margin", "raw_x", 8),
    ("extensive_margin", "brol_ft_sinkhorn", 4),
    ("intensive_margin", "raw_x", 8),
    ("intensive_margin", "brol_ft_sinkhorn", 4),
)
LABELS = {"raw_x": "Raw-X DML", "brol_ft_sinkhorn": "BROL-DML"}
REFIT_FIELDS = {"estimate": 6, "cluster_se": 6, "cluster_p": 4,
                "cluster_ci_low": 6, "cluster_ci_high": 6}
COUNTS = {"extensive_margin": (35254, 4537), "intensive_margin": (28658, 4118)}
MARGIN = None
METHOD = None
BINARY = None


def load_margin_module():
    # The original file imports a causal-forest workflow only for its separate
    # report and orchestration functions. Keep its used definitions unchanged.
    source = ast.parse(SOURCE.read_text(encoding="utf8"), filename=str(SOURCE))
    imports = [node for node in source.body if isinstance(node, ast.Import)
               and [alias.name for alias in node.names] == ["_support.full_crossfit_pipeline"]]
    if len(imports) != 1:
        raise RuntimeError("Unexpected imports in the archived margin source")
    source.body.remove(imports[0])
    margin = ModuleType("original_margin_pipeline")
    margin.__file__ = str(SOURCE)
    exec(compile(source, str(SOURCE), "exec"), margin.__dict__)
    return margin


def start_worker(panel, model_args, specification, method):
    global MARGIN, METHOD, BINARY
    MARGIN = load_margin_module()
    roles.start_worker(panel, model_args)
    METHOD = method
    BINARY = specification == "extensive_margin"
    if METHOD != "raw_x":
        MARGIN.torch.set_num_threads(1)
        props = MARGIN.torch.cuda.get_device_properties(pilot.MODEL_ARGS.device)
        if props.multi_processor_count != 26:
            raise RuntimeError(f"Unexpected effective CUDA multiprocessor count {props}")


def fit_draw(draw):
    started = perf_counter()
    samples = pilot.sample_panel(draw).sort_values(roles.SOURCE_ROW, kind="stable")
    bundle = MARGIN.prepare_dataset(samples, pilot.Config())
    ordered = MARGIN.ordered_from_bundle(bundle)
    source_rows = ordered[roles.SOURCE_ROW].to_numpy()
    splits = roles.build_splits(source_rows)
    groups = ordered["bootstrap_block"].to_numpy()
    sample_hash = sha256(np.column_stack([source_rows, groups]).astype("<i8").tobytes()).hexdigest()
    X, Y, T = (bundle[name] for name in ("x_all", "y_all", "t_all"))
    Y, T = Y.astype(float), T.astype(float)
    observed_y, observed_t = np.full(len(Y), np.nan), np.full(len(T), np.nan)
    args = pilot.MODEL_ARGS
    epochs = []
    with warnings.catch_warnings(), open(os.devnull, "w") as sink:
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for fold, (train, test, encoder_roles, nuisance_cv) in enumerate(splits, 1):
            fit_x, test_x = X[train], X[test]
            if METHOD != "raw_x":
                device = MARGIN.core.resolve_device(args.device)
                with redirect_stdout(sink), patch.object(MARGIN, "train_test_split", return_value=encoder_roles) as splitter:
                    model, _, audit = MARGIN.fit_encoder_fold(
                        fit_x, Y[train], T[train], args, args.seed + 10_000 * fold, fold, BINARY,
                    )
                if splitter.call_count != 1:
                    raise RuntimeError("The original margin encoder did not use the designated split")
                fit_x = MARGIN.core.encode_model(model, fit_x, args.encode_batch_size, device)
                test_x = MARGIN.core.encode_model(model, test_x, args.encode_batch_size, device)
                epochs.append(audit["epochs_ran"])
                del model
                MARGIN.torch.cuda.empty_cache()
            fit_x, test_x = fit_x.astype(float), test_x.astype(float)
            lasso = dict(cv=nuisance_cv, max_iter=10000, n_jobs=1)
            observed_y[test] = LassoCV(random_state=args.seed + fold, **lasso).fit(fit_x, Y[train]).predict(test_x)
            observed_t[test] = LassoCV(random_state=args.seed + fold + 100, **lasso).fit(fit_x, T[train]).predict(test_x)
    if not np.isfinite(np.column_stack([observed_y, observed_t])).all():
        raise RuntimeError("Cross-fitting failed to predict all held-out rows")
    design = sm.add_constant(T - observed_t, has_constant="add")
    fit = sm.OLS(Y - observed_y, design).fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}, use_t=False,
    )
    theta, se = float(fit.params[1]), float(fit.bse[1])
    interval = fit.conf_int()[1].tolist()
    return {"draw": draw, "rows": len(ordered), "distinct_original_firms": int(ordered.stkcd.nunique()),
            "drawn_firm_blocks": int(np.unique(groups).size), "estimate": theta, "cluster_se": se,
            "cluster_p": float(fit.pvalues[1]), "cluster_ci_low": interval[0], "cluster_ci_high": interval[1],
            "heldout_rows": [len(test) for _, test, _, _ in splits], "epochs": epochs,
            "original_row_roles_preserved": True, "sample_sha256": sample_hash,
            "seconds": perf_counter() - started}


def validate_draw(result, index, specification):
    if (result["draw"] != index or result["drawn_firm_blocks"] != COUNTS[specification][1]
            or sum(result["heldout_rows"]) != result["rows"]
            or not result["original_row_roles_preserved"]
            or not np.isfinite([result[key] for key in REFIT_FIELDS]).all()
            or result["cluster_se"] <= 0):
        raise RuntimeError(f"Invalid draw {specification}: {result}")


def run_baseline(panel, model_args, specification, method, refs):
    start_worker(panel, model_args, specification, method)
    keys = pd.read_csv(REFERENCE / f"{specification}_ordered_keys.csv", dtype={"anchor_key": str})
    pd.testing.assert_frame_equal(pilot.PANEL[list(keys.columns)].reset_index(drop=True), keys,
                                  check_dtype=False)
    roles.verify_reference_roles(REFERENCE / f"{specification}_{method}_oof.csv")
    original = refs.loc[(refs.specification == specification) & (refs.method == LABELS[method])].iloc[0]
    rebuilt = fit_draw(0)
    validate_draw(rebuilt, 0, specification)
    if (rebuilt["rows"], rebuilt["distinct_original_firms"]) != COUNTS[specification]:
        raise RuntimeError(f"Original samples disagree for {specification}: {rebuilt}")
    expected = {key: float(original[key]) for key in REFIT_FIELDS}
    matches = {key: round(rebuilt[key], decimals) == round(expected[key], decimals)
               for key, decimals in REFIT_FIELDS.items()}
    archived_epochs = []
    if method != "raw_x":
        archived_epochs = pd.read_csv(REFERENCE / f"{specification}_{method}_fold_audit.csv").epochs_ran.tolist()
        matches["epochs"] = rebuilt["epochs"] == archived_epochs
    audit = {"table11_reference": expected, "retrained": rebuilt, "matches_at_manuscript_precision": matches,
             "reference_epochs": archived_epochs, "original_firm_years_and_outer_folds_match": True}
    write_json(WORK / specification / method / "baseline.json", audit)
    print(f"BASELINE {specification} {method} {json.dumps(audit)}", flush=True)
    return audit


def add_draws(panel, model_args, specification, method, workers, count, baseline):
    output = WORK / specification / method
    draw_dir = output / "per_draw"
    draw_dir.mkdir(exist_ok=True)
    existing = {}
    for index in range(1, count + 1):
        path = draw_dir / f"draw_{index:04d}.json"
        if path.exists():
            existing[index] = json.loads(path.read_text(encoding="utf8"))
            validate_draw(existing[index], index, specification)
    todo = [index for index in range(1, count + 1) if index not in existing]
    print(f"STAGE_START {specification} {method} {len(existing)}/{count} workers={workers}", flush=True)
    started = perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                 initializer=start_worker, initargs=(panel, model_args, specification, method)) as pool:
            # Wait for results in draw ID order for reproducible progress logs.
            for index, result in zip(todo, pool.map(fit_draw, todo), strict=True):
                validate_draw(result, index, specification)
                existing[index] = result
                write_json(draw_dir / f"draw_{index:04d}.json", result)
                print(f"DRAW {specification} {method} {len(existing)}/{count} draw={index} seconds={result['seconds']:.2f}", flush=True)
    results = pd.DataFrame(existing.values()).sort_values("draw")
    theta, se = (baseline["table11_reference"][key] for key in ("estimate", "cluster_se"))
    results["bootstrap_t"] = (results["estimate"] - theta) / results["cluster_se"]
    low_t, high_t = np.quantile(results["bootstrap_t"], [0.025, 0.975])
    interval = [float(theta - high_t * se), float(theta - low_t * se)]
    results.to_csv(output / "draws.csv", index=False)
    summary = {"specification": specification, "method": LABELS[method], "completed_draws": len(results),
               "table11_point_estimate": theta, "table11_cluster_se": se, "bootstrap_t_ci_95": interval,
               "se_of_bootstrap_estimates": float(results.estimate.std(ddof=1)), "workers": workers,
               "current_session_wall_seconds": perf_counter() - started}
    write_json(output / "summary.json", summary)
    print(f"STAGE_COMPLETE {json.dumps(summary)}", flush=True)
    return summary


def main():
    global REFERENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["preflight", "run"])
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    options = parser.parse_args()
    REFERENCE = options.reference.resolve()
    protocol = json.loads((REFERENCE / "run_protocol.json").read_text(encoding="utf8"))
    model_args = protocol["args"]
    cfg = pilot.Config()
    for key, path in (("search", cfg.search_path), ("innovation", cfg.innovation_path)):
        if sha(path) != protocol["data_hashes"][key]:
            raise RuntimeError(f"{key} differs from the original input")
    source_paths = [Path(__file__), SOURCE, ROOT / "scripts/run_brol_cloud_mps26.sh",
                    Path(pilot.__file__), Path(roles.__file__), Path(load_margin_module().core.__file__),
                    ROOT / "src/config.py", ROOT / "src/data_utils.py"]
    identity = {str(path.resolve().relative_to(ROOT)): sha(path) for path in source_paths}
    reference_label = REFERENCE.relative_to(ROOT) if REFERENCE.is_relative_to(ROOT) else Path("reference")
    identity.update({str(reference_label / path.name): sha(path)
                     for path in sorted(REFERENCE.iterdir()) if path.is_file()})
    manifest_path = WORK / "inputs.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf8")) != identity:
        raise RuntimeError("The run inputs differ from the recorded baseline inputs")
    write_json(manifest_path, identity)
    panels = {}
    margin = load_margin_module()
    raw = margin.load_raw_panel(cfg)
    for specification in COUNTS:
        panels[specification], _ = margin.margin_design(raw, cfg, specification)
    audits = {}
    refs = pd.read_csv(REFERENCE / "clustered_results.csv")
    for specification, method, _ in STAGES:
        stage = WORK / specification / method
        stage.mkdir(parents=True, exist_ok=True)
        if options.phase == "preflight":
            audit = run_baseline(panels[specification], model_args, specification, method, refs)
        else:
            audit = json.loads((stage / "baseline.json").read_text(encoding="utf8"))
        audits[(specification, method)] = audit
    if not all(audit["matches_at_manuscript_precision"]["estimate"] for audit in audits.values()):
        raise RuntimeError("At least one retrained baseline differs from the Table 11 coefficient at six decimals")
    print("ALL_FOUR_TABLE11_COEFFICIENTS_VERIFIED", flush=True)
    if options.phase == "preflight":
        return
    summaries = [add_draws(panels[specification], model_args, specification, method, workers, 299,
                           audits[(specification, method)]) for specification, method, workers in STAGES]
    for specification in COUNTS:
        a = pd.read_csv(WORK / specification / "raw_x/draws.csv")
        b = pd.read_csv(WORK / specification / "brol_ft_sinkhorn/draws.csv")
        columns = ["draw", "rows", "drawn_firm_blocks", "distinct_original_firms", "heldout_rows", "sample_sha256"]
        pd.testing.assert_frame_equal(a[columns], b[columns])
        np.testing.assert_array_equal(a.draw.to_numpy(), np.arange(1, 300))
    write_json(WORK / "acceptance.json", {"accepted": True, "total_draws": sum(s["completed_draws"] for s in summaries),
                                         "same_draws_within_margin": True, "stages": summaries})


if __name__ == "__main__":
    main()
