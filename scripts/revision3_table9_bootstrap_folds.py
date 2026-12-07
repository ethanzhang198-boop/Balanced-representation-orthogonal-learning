"""Reuse Table 9's observation-level fit, validation and test roles on firm resamples."""

import json
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

import revision3_firm_bootstrap_timing as pilot
from src.data_utils import split_panel


SOURCE_ROW = "_table9_source_row"
TABLE9_SPLITS = []


def start_worker(panel, arguments):
    config = pilot.Config()
    ordered = pd.concat(
        split_panel(panel, config.train_end, config.valid_year), ignore_index=True,
    )
    ordered[SOURCE_ROW] = np.arange(len(ordered))
    pilot.start_worker(ordered, arguments)
    TABLE9_SPLITS.clear()
    for fold, (train, test) in enumerate(
        KFold(3, shuffle=True, random_state=arguments["seed"]).split(ordered), 1,
    ):
        fit, validation = train_test_split(
            train,
            test_size=arguments["inner_valid_fraction"],
            shuffle=True,
            random_state=arguments["seed"] + 10_000 * fold,
        )
        nuisance_cv = [(train[fit], train[valid]) for fit, valid in KFold(3).split(train)]
        TABLE9_SPLITS.append((train, test, fit, validation, nuisance_cv))


def verify_reference_roles(path):
    expected = pd.read_csv(path, usecols=["outer_fold"])["outer_fold"].to_numpy()
    outer_roles = np.zeros(len(pilot.PANEL), dtype=int)
    for fold, (_, test, _, _, _) in enumerate(TABLE9_SPLITS, 1):
        outer_roles[test] = fold
    np.testing.assert_array_equal(outer_roles, expected)


def expand_role(role, starts, counts):
    """Expand ordered source-row positions into all their copies in the current draw."""
    sizes = counts[role]
    offsets = np.cumsum(sizes) - sizes
    return np.repeat(starts[role] - offsets, sizes) + np.arange(sizes.sum())


def verify_partition(left, right, source_rows):
    if not len(left) or not len(right):
        raise RuntimeError("A fit or validation role has no observations.")
    if np.intersect1d(source_rows[left], source_rows[right]).size:
        raise RuntimeError("A sampled copy of an original row crossed its original role.")


def build_splits(source_rows):
    if np.any(np.diff(source_rows) < 0):
        raise RuntimeError("Resampled observations must remain in original row order.")
    counts = np.bincount(source_rows, minlength=len(pilot.PANEL))
    starts = np.cumsum(counts) - counts
    splits = []
    for original_train, original_test, original_fit, original_valid, original_cv in TABLE9_SPLITS:
        train = expand_role(original_train, starts, counts)
        test = expand_role(original_test, starts, counts)
        verify_partition(train, test, source_rows)
        if len(train) + len(test) != len(source_rows):
            raise RuntimeError("An outer split did not cover all sampled rows.")
        fit = expand_role(original_fit, starts, counts)
        valid = expand_role(original_valid, starts, counts)
        verify_partition(fit, valid, source_rows)
        if len(fit) + len(valid) != len(train):
            raise RuntimeError("The encoder split did not cover outer training rows.")
        encoder_roles = (np.searchsorted(train, fit), np.searchsorted(train, valid))
        nuisance_cv = []
        for original_nuisance_train, original_nuisance_valid in original_cv:
            left = expand_role(original_nuisance_train, starts, counts)
            right = expand_role(original_nuisance_valid, starts, counts)
            verify_partition(left, right, source_rows)
            if len(left) + len(right) != len(train):
                raise RuntimeError("A nuisance split did not cover outer training rows.")
            nuisance_cv.append((np.searchsorted(train, left), np.searchsorted(train, right)))
        splits.append((train, test, encoder_roles, nuisance_cv))
    return splits


def run_draw(draw, audit_only=False):
    started = perf_counter()
    samples = pilot.sample_panel(draw).sort_values(SOURCE_ROW, kind="stable")
    bundle = pilot.prepare_dataset(pilot.Config(), df=samples)
    ordered = pd.concat([bundle["train_df"], bundle["valid_df"], bundle["test_df"]])
    source_rows = ordered[SOURCE_ROW].to_numpy()
    block_ids = ordered["bootstrap_block"].to_numpy()
    splits = build_splits(source_rows)
    result = {
        "draw": draw,
        "rows": len(ordered),
        "drawn_firm_blocks": int(np.unique(block_ids).size),
        "distinct_original_firms": int(ordered["stkcd"].nunique()),
        "heldout_rows": [len(test) for _, test, _, _ in splits],
        "original_row_roles_preserved": True,
    }
    if not audit_only:
        result.update(pilot.fit_draw(bundle, block_ids, splits))
    result["seconds"] = perf_counter() - started
    return result


def verify_baseline(result, path):
    reference = json.loads(Path(path).read_text(encoding="utf8"))
    old = reference["frozen_predictions"]
    distribution = NormalDist()
    theta = result["estimate"]
    se = result["cluster_se"]
    expected = {
        "estimate": theta,
        "cluster_se": se,
        "cluster_p": 2 * distribution.cdf(-abs(theta / se)),
        "cluster_ci_low": theta + se * distribution.inv_cdf(0.025),
        "cluster_ci_high": theta + se * distribution.inv_cdf(0.975),
    }
    checks = {
        key: round(value, 4 if key == "cluster_p" else 6)
        == round(old[key], 4 if key == "cluster_p" else 6)
        for key, value in expected.items()
    }
    checks["epochs"] = result["epochs"] == reference["epochs"]
    if not all(checks.values()):
        raise RuntimeError(f"Original-design bootstrap baseline disagrees with Table 9: {checks}, {expected}")
    return {"baseline_inference": expected, "agrees_at_manuscript_precision": checks}
