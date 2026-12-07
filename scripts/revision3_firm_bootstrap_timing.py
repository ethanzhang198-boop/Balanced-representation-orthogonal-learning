"""Measure full BROL-DML refits on firm-level resamples of the empirical panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import Config
from src.data_utils import load_panel, prepare_dataset

CONFIG_FILE = ROOT / "outputs/exp02_empirical_core_ablation_full_crossfit/run_config.json"
DRAW_SEED = 930_300_000
PANEL = None
POSITIONS = None
MODEL_ARGS = None


def start_worker(panel, arguments):
    global PANEL, POSITIONS, MODEL_ARGS
    PANEL = panel
    POSITIONS = list(panel.groupby("stkcd", sort=True).indices.values())
    MODEL_ARGS = argparse.Namespace(**arguments)


def require_disjoint(groups, train, test):
    if np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("An original firm occurs on both sides of a split.")


def sample_panel(draw):
    rng = np.random.default_rng(DRAW_SEED + draw)
    draws = np.arange(len(POSITIONS)) if draw == 0 else rng.integers(len(POSITIONS), size=len(POSITIONS))
    blocks = [POSITIONS[index] for index in draws]
    positions = np.concatenate(blocks)
    samples = PANEL.iloc[positions].copy()
    samples["bootstrap_block"] = np.repeat(np.arange(len(blocks)), [len(block) for block in blocks])
    if samples.duplicated(["bootstrap_block", "year"]).any():
        raise ValueError("A sampled block contains a duplicated firm-year.")
    lengths = PANEL.groupby("stkcd")["year"].size()
    sampled = samples.groupby("bootstrap_block")["stkcd"].agg(["first", "size", "nunique"])
    np.testing.assert_array_equal(sampled["nunique"], np.ones(len(blocks)))
    np.testing.assert_array_equal(sampled["size"], lengths.loc[sampled["first"]])
    return samples


def prepare_draw(draw):
    bundle = prepare_dataset(Config(), df=sample_panel(draw))
    ordered = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]])
    firms = ordered["stkcd"].to_numpy()
    block_ids = ordered["bootstrap_block"].to_numpy()
    x = bundle["x_all"]
    folds = list(GroupKFold(n_splits=3).split(x, groups=firms))
    np.testing.assert_array_equal(np.sort(np.concatenate([test for _, test in folds])), np.arange(len(x)))
    splits = []
    for fold, (train, test) in enumerate(folds, 1):
        require_disjoint(firms, train, test)
        groups = firms[train]
        seed = MODEL_ARGS.seed + 10_000 * fold
        inner = GroupShuffleSplit(n_splits=1, test_size=MODEL_ARGS.inner_valid_fraction, random_state=seed)
        encoder_fit, encoder_valid = next(inner.split(train, groups=groups))
        require_disjoint(groups, encoder_fit, encoder_valid)
        nuisance_cv = list(GroupKFold(n_splits=3).split(train, groups=groups))
        for nuisance_train, nuisance_test in nuisance_cv:
            require_disjoint(groups, nuisance_train, nuisance_test)
        splits.append((train, test, (encoder_fit, encoder_valid), nuisance_cv))
    return bundle, firms, block_ids, splits


def run_draw(draw, audit_only=False):
    started = perf_counter()
    bundle, firms, block_ids, splits = prepare_draw(draw)
    result = {
        "draw": draw,
        "rows": len(firms),
        "drawn_firm_blocks": int(np.unique(block_ids).size),
        "distinct_original_firms": int(np.unique(firms).size),
        "heldout_rows": [len(test) for _, test, _, _ in splits],
        "firm_disjoint_splits": True,
    }
    if not audit_only:
        result.update(fit_draw(bundle, block_ids, splits))
    result["seconds"] = perf_counter() - started
    return result


def fit_draw(bundle, block_ids, splits):
    import torch
    import exp02_empirical_core_ablation_full_crossfit as core

    args = MODEL_ARGS
    torch.set_num_threads(1)
    device = core.resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    x, y, d = (bundle[name] for name in ("x_all", "y_all", "t_all"))
    y_hat = np.full(len(y), np.nan)
    d_hat = np.full(len(d), np.nan)
    epochs = []
    for fold, (train, test, encoder_split, nuisance_cv) in enumerate(splits, 1):
        # The frozen encoder function calls this splitter once to select its checkpoint.
        # Use the audited group split for that call, leaving model training intact.
        with patch.object(core, "train_test_split", return_value=encoder_split) as splitter:
            model, _, metadata = core.fit_encoder_on_outer_training_fold(
                x[train], y[train], d[train], core.SPEC_LIBRARY["ft_sinkhorn"],
                args, args.seed + 10_000 * fold, fold,
            )
            if splitter.call_count != 1:
                raise RuntimeError("The frozen encoder did not consume its designated split.")
        z_train = core.encode_model(model, x[train], args.encode_batch_size, device).astype(float)
        z_test = core.encode_model(model, x[test], args.encode_batch_size, device).astype(float)
        regression = dict(cv=nuisance_cv, max_iter=10000, n_jobs=1)
        y_hat[test] = LassoCV(random_state=args.seed + fold, **regression).fit(z_train, y[train]).predict(z_test)
        d_hat[test] = LassoCV(random_state=args.seed + fold + 100, **regression).fit(z_train, d[train]).predict(z_test)
        epochs.append(metadata["epochs_ran"])
        del model
    if not np.isfinite(np.column_stack([y_hat, d_hat])).all():
        raise RuntimeError("Cross-fitting failed to produce finite predictions.")
    design = sm.add_constant(np.asarray(d, float) - d_hat, has_constant="add")
    fit = sm.OLS(np.asarray(y, float) - y_hat, design).fit(
        cov_type="cluster", cov_kwds={"groups": block_ids, "use_correction": True}, use_t=False,
    )
    if not np.isfinite([fit.params[1], fit.bse[1]]).all() or fit.bse[1] <= 0:
        raise RuntimeError("The final regression did not yield a usable estimate and standard error.")
    return {
        "estimate": float(fit.params[1]),
        "cluster_se": float(fit.bse[1]),
        "epochs": epochs,
        "cuda_visible_multiprocessors": (
            torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else None
        ),
        "gpu_peak_reserved_mib": (
            torch.cuda.max_memory_reserved(device) / (1024 ** 2) if device.type == "cuda" else None
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=10)
    parser.add_argument("--first-draw", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    cli = parser.parse_args()
    if min(cli.draws, cli.workers, cli.first_draw) < 1:
        parser.error("draws, workers and first draw must be positive")

    arguments = json.loads(CONFIG_FILE.read_text(encoding="utf8"))["args"]
    arguments["device"] = cli.device
    started = perf_counter()
    panel = load_panel(Config()).reset_index(drop=True)
    if len(panel) != 35254 or panel["stkcd"].nunique() != 4537 or panel.duplicated(["stkcd", "year"]).any():
        raise RuntimeError("Unexpected empirical panel.")
    setup_seconds = perf_counter() - started
    draws = range(cli.first_draw, cli.first_draw + cli.draws)
    cli.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()

    def save_draw(result):
        path = cli.output / f"draw_{result['draw']:04d}.json"
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        print(json.dumps(result), flush=True)

    if cli.workers == 1 or cli.audit_only:
        start_worker(panel, arguments)
        for draw in draws:
            save_draw(run_draw(draw, cli.audit_only))
    else:
        with ProcessPoolExecutor(
            max_workers=cli.workers, mp_context=mp.get_context("spawn"),
            initializer=start_worker, initargs=(panel, arguments),
        ) as pool:
            for future in as_completed([pool.submit(run_draw, draw) for draw in draws]):
                save_draw(future.result())

    wall = perf_counter() - started
    summary = {
        "stage": "data_and_split_audit" if cli.audit_only else "full_gpu_refit_timing",
        "workers": cli.workers if not cli.audit_only else 1,
        "draws": cli.draws,
        "panel_load_seconds": setup_seconds,
        "wall_seconds": wall,
        "draws_per_hour": 3600 * cli.draws / wall,
    }
    (cli.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
