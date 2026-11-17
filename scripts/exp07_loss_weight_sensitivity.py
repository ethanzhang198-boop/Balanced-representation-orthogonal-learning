"""Loss-weight sensitivity with HC3 and firm-clustered inference."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from exp08_firm_clustered_inference import compare_fit, validate_predictions

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.data_utils import prepare_dataset

SETTINGS = {
    "default_rerun": (1.0, 0.30, 0.10),
    "treatment_half": (1.0, 0.15, 0.10),
    "treatment_double": (1.0, 0.60, 0.10),
    "balance_half": (1.0, 0.30, 0.05),
    "balance_double": (1.0, 0.30, 0.20),
    "joint_A": (2.0, 0.10, 0.05),
    "joint_B": (2.0, 0.10, 0.03),
    "joint_C": (3.0, 0.10, 0.05),
    "joint_D": (1.0, 0.60, 0.20),
}


def summarize(output_dir, reference_dir, settings):
    bundle = prepare_dataset(Config())
    ordered = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]], ignore_index=True)
    Y, D = bundle["y_all"], bundle["t_all"]
    groups = ordered.stkcd.to_numpy()
    folds = np.zeros(len(Y), dtype=int)
    for fold, (_, test) in enumerate(KFold(3, shuffle=True, random_state=42).split(Y), 1):
        folds[test] = fold
    rows = []
    for setting, folder, weights in [("Reference", reference_dir, (1.0, 0.30, 0.10))] + [
        (name, output_dir.parent/f"{output_dir.name}_{name}", SETTINGS[name]) for name in settings
    ]:
        metadata = json.loads((folder/"metadata_ft_sinkhorn.json").read_text(encoding="utf-8"))
        arguments = metadata["args"]
        expected = dict(seed=42, epochs=100, d_model=64, n_heads=4, n_layers=4,
                        latent_dim=32, dropout=0.1, lr=0.001, weight_decay=0.0001,
                        batch_size=1024, encode_batch_size=4096, patience=5,
                        inner_valid_fraction=0.15, outcome_weight=weights[0],
                        treatment_weight=weights[1], sinkhorn_weight=weights[2], stability_weight=0.02)
        for key, value in expected.items():
            if arguments.get(key) != value:
                raise ValueError(f"{setting}: unexpected {key}={arguments.get(key)}.")
        audit = pd.read_csv(folder/"fold_audit_ft_sinkhorn.csv")
        if len(audit) != 3 or not audit.train_test_overlap_n.eq(0).all() or audit.heldout_DY_used_for_encoder.any():
            raise ValueError(f"{setting}: fold separation checks failed.")
        predictions = pd.read_csv(folder/"oof_nuisance_ft_sinkhorn.csv")
        validate_predictions(predictions, Y, folds)
        result = compare_fit(Y, D, groups, predictions.y_hat_oof, predictions.t_hat_oof)
        original = pd.read_csv(folder/"effect_ft_sinkhorn.csv").iloc[0]
        for key, column in [("estimate", "estimate"), ("hc3_se", "std_err"), ("hc3_p", "p_value")]:
            if not np.isclose(result[key], original[column], rtol=0, atol=1e-9):
                raise ValueError(f"{setting}: saved {column} does not match reconstructed inference.")
        rows.append(dict(setting=setting, lambda_Y=weights[0], lambda_D=weights[1],
                         lambda_B=weights[2], lambda_S=0.02, **result,
                         outcome_oof_r2=r2_score(Y, predictions.y_hat_oof),
                         treatment_oof_r2=r2_score(D, predictions.t_hat_oof)))
    table = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir/"weight_sensitivity.csv", index=False)
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", choices=list(SETTINGS), nargs="+", default=list(SETTINGS))
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-name", default="exp07_loss_weight_sensitivity")
    parser.add_argument("--reference-dir", type=Path, default=ROOT/"outputs/exp02_empirical_core_ablation_full_crossfit")
    args = parser.parse_args()
    if Path(args.output_name).name != args.output_name or args.output_name in {"", ".", ".."}:
        raise ValueError("--output-name must be a folder name.")
    output_dir = ROOT/"outputs"/args.output_name
    if not args.summarize_only:
        for name in args.settings:
            wy, wd, wb = SETTINGS[name]
            folder = output_dir.parent/f"{output_dir.name}_{name}"
            if folder.exists():
                raise FileExistsError(folder)
            command = [sys.executable, "-B", str(ROOT/"scripts/exp02_empirical_core_ablation_full_crossfit.py"),
                       "--specs", "ft_sinkhorn", "--seed", "42", "--outcome-weight", str(wy),
                       "--treatment-weight", str(wd), "--sinkhorn-weight", str(wb),
                       "--stability-weight", "0.02", "--device", args.device,
                       "--output-name", folder.name]
            env = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    summarize(output_dir, args.reference_dir, args.settings)


if __name__ == "__main__":
    main()
