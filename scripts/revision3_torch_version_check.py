"""Compare frozen and freshly trained Table 9 BROL-DML on the same panel."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
import statsmodels.api as sm
import torch

import exp02_empirical_core_ablation_full_crossfit as core

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.data_utils import prepare_dataset, set_seed

WORKBOOK_HASHES = {
    "search_path": "78b19287df4f80b607fc7721054abe7ca2c9ac418a5dab3ac1d2e55b0aeadb21",
    "innovation_path": "20cddffc2164d88a947f068e5bf46bd26c3c1e6b112a193b5b70a2db8a586371",
}


def summarize(y, d, yhat, dhat, firms):
    columns = ["t_res"]
    design = sm.add_constant(pd.DataFrame((d - dhat).reshape(-1, 1), columns=columns))
    result = sm.OLS(y - yhat, design).fit(
        cov_type="cluster",
        cov_kwds={"groups": firms, "use_correction": True},
        use_t=False,
    )
    hc3 = core.residual_hc3(y, d, yhat, dhat)
    return {
        "estimate": float(result.params["t_res"]),
        "hc3_se": hc3["std_err"],
        "hc3_p": hc3["p_value"],
        "cluster_se": float(result.bse["t_res"]),
        "cluster_p": float(result.pvalues["t_res"]),
        "cluster_ci_low": float(result.conf_int().loc["t_res", 0]),
        "cluster_ci_high": float(result.conf_int().loc["t_res", 1]),
        "outcome_oof_r2": r2_score(y, yhat),
        "exposure_oof_r2": r2_score(d, dhat),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--environment-output", type=Path, help="Record the environment for the bootstrap.")
    cli = parser.parse_args()

    config = Config()
    for name, expected in WORKBOOK_HASHES.items():
        if hashlib.sha256(getattr(config, name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Archival hash mismatch for {name}")
    manifest_path = ROOT / "outputs/exp02_empirical_core_ablation_full_crossfit/run_config.json"
    model = argparse.Namespace(**json.loads(manifest_path.read_text())["args"])
    config.seed = model.seed
    set_seed(config.seed)
    core.resolve_device(model.device)
    bundle = prepare_dataset(config)
    panel = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]])
    firms = panel["stkcd"].to_numpy()
    keys_path = cli.reference / "ordered_keys.csv"
    predictions_path = cli.reference / "oof_nuisance.csv"
    if not keys_path.is_file():
        keys_path = cli.reference / "baseline_continuous_ordered_keys.csv"
    if not predictions_path.is_file():
        predictions_path = cli.reference / "baseline_continuous_brol_ft_sinkhorn_oof.csv"
    np.testing.assert_array_equal(panel[["stkcd", "year"]], pd.read_csv(keys_path)[["stkcd", "year"]])

    y, d = bundle["y_all"].astype(float), bundle["t_all"].astype(float)
    old_oof = pd.read_csv(predictions_path)
    keys = ["y_hat_oof", "t_hat_oof"]
    frozen = summarize(y, d, old_oof[keys[0]].to_numpy(), old_oof[keys[1]].to_numpy(), firms)
    prior_reports = pd.read_csv(cli.reference / "clustered_results.csv")
    old_table = prior_reports.query("specification == 'baseline_continuous' and method == 'BROL-DML'").iloc[0]
    published = ["estimate", "hc3_se", "hc3_p", "cluster_se", "cluster_p", "cluster_ci_low", "cluster_ci_high"]
    np.testing.assert_allclose([frozen[field] for field in published], old_table[published].astype(float), atol=1e-10, rtol=0)
    print("FROZEN_RESULT " + json.dumps(frozen), flush=True)

    started = perf_counter()
    _, yhat, dhat, _, folds, _, audit = core.fully_crossfitted_representation_dml(
        bundle["x_all"], y, d, core.SPEC_LIBRARY["ft_sinkhorn"], config.folds, config.seed, model,
    )
    np.testing.assert_array_equal(folds, old_oof["outer_fold"])
    fresh = summarize(y, d, yhat, dhat, firms)
    result = {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "n": len(y),
        "firms": int(np.unique(firms).size),
        "seed": config.seed,
        "folds": config.folds,
        "epochs": audit["epochs_ran"].tolist(),
        "frozen_predictions": frozen,
        "fresh_training": fresh,
        "same_at_manuscript_precision": {
            field: round(fresh[field], 4 if field.endswith("_p") or field.endswith("_r2") else 6)
            == round(frozen[field], 4 if field.endswith("_p") or field.endswith("_r2") else 6)
            for field in fresh
        },
        "max_abs_oof_difference": {
            "outcome": float(np.max(np.abs(yhat - old_oof[keys[0]]))),
            "exposure": float(np.max(np.abs(dhat - old_oof[keys[1]]))),
        },
        "fit_seconds": perf_counter() - started,
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if cli.environment_output:
        if not all(result["same_at_manuscript_precision"].values()):
            raise RuntimeError("The Table 9 reference check failed at manuscript precision.")
        packages = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
                    "statsmodels": "statsmodels", "openpyxl": "openpyxl"}
        environment = {
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "gpu": result["gpu"],
            "cuda_visible_multiprocessors": torch.cuda.get_device_properties(0).multi_processor_count,
            "table9_check_sha256": hashlib.sha256(cli.output.read_bytes()).hexdigest(),
            **{name: version(package) for name, package in packages.items()},
        }
        cli.environment_output.parent.mkdir(parents=True, exist_ok=True)
        cli.environment_output.write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    print("FRESH_RESULT " + json.dumps(fresh), flush=True)


if __name__ == "__main__":
    main()
