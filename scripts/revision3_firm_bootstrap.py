"""Run the verified, resumable firm-level BROL-DML block bootstrap."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import math
from importlib.metadata import version
import multiprocessing as mp
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import torch

import revision3_firm_bootstrap_timing as pilot
from revision3_torch_version_check import WORKBOOK_HASHES


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def validate_draw(result, draw, role_key="firm_disjoint_splits"):
    if (
        result["draw"] != draw
        or result["cuda_visible_multiprocessors"] != 26
        or not result[role_key]
        or result["drawn_firm_blocks"] != 4537
        or not math.isfinite(result["estimate"])
        or not math.isfinite(result["cluster_se"])
        or result["cluster_se"] <= 0
    ):
        raise ValueError(f"Invalid bootstrap result for draw {draw}: {result}")


def existing_draw(path, index, role_key):
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf8"))
    validate_draw(result, index, role_key)
    return result


def ensure_reference(check_path, environment_path):
    check = json.loads(check_path.read_text(encoding="utf8"))
    environment = json.loads(environment_path.read_text(encoding="utf8"))
    if (
        sha(check_path) != environment["table9_check_sha256"]
        or check["torch"] != "2.11.0+cu128"
        or check["torch_cuda"] != "12.8"
        or check["n"] != 35254
        or check["firms"] != 4537
        or not check["same_at_manuscript_precision"]
        or not all(check["same_at_manuscript_precision"].values())
    ):
        raise RuntimeError("The Table 9 end-to-end verification did not pass.")
    if (
        torch.__version__ != environment["torch"]
        or torch.version.cuda != environment["cuda"]
        or torch.cuda.get_device_name() != environment["gpu"]
        or check["gpu"] != environment["gpu"]
        or torch.cuda.get_device_properties(0).multi_processor_count != environment["cuda_visible_multiprocessors"]
    ):
        raise RuntimeError("The job is not using the verified environment and GPU.")
    packages = {"numpy": "numpy", "pandas": "pandas", "scipy": "scipy", "sklearn": "scikit-learn",
                "statsmodels": "statsmodels", "openpyxl": "openpyxl"}
    if (
        platform.python_version() != environment["python"]
        or torch.backends.cudnn.version() != environment["cudnn"]
        or any(version(package) != environment[key] for key, package in packages.items())
    ):
        raise RuntimeError("A locked software version has changed.")
    return environment


def update_manifest(path, desired):
    if path.exists():
        current = json.loads(path.read_text(encoding="utf8"))
        previous_target = current.pop("draws")
        settings = {key: value for key, value in desired.items() if key != "draws"}
        if current != settings:
            raise RuntimeError("Existing checkpoints belong to a different run.")
        if desired["draws"] < previous_target:
            raise RuntimeError(f"The current run already targets {previous_target} draws.")
        if desired["draws"] == previous_target:
            return
    write_json(path, desired)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table9-check", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--table9-roles",
        type=Path,
        help="Archived OOF file used to verify Table 9 observation-level folds. "
        "Preserve all original row roles on firm resamples.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--draws", type=int, default=299)
    args = parser.parse_args()
    if args.workers < 1 or args.draws < 2:
        parser.error("workers must be positive and at least two draws are required")
    environment = ensure_reference(args.table9_check, args.environment)
    if args.table9_roles:
        import revision3_table9_bootstrap_folds as engine
        role_key = "original_row_roles_preserved"
    else:
        engine = pilot
        role_key = "firm_disjoint_splits"

    model_args = json.loads(pilot.CONFIG_FILE.read_text(encoding="utf8"))["args"]
    config = pilot.Config()
    inputs = {name: sha(getattr(config, name)) for name in WORKBOOK_HASHES}
    if inputs != WORKBOOK_HASHES:
        raise RuntimeError("The bootstrap workbooks differ from the verified Table 9 inputs.")
    tagged_model_files = [Path(__file__), Path(pilot.__file__), pilot.ROOT / "scripts/exp02_empirical_core_ablation_full_crossfit.py"]
    manifest = {
        "analysis": "Firm-pairs bootstrap-t of the continuous empirical BROL-DML coefficient",
        "environment": environment,
        "reference_sha256": sha(args.table9_check),
        "config_sha256": sha(pilot.CONFIG_FILE),
        "source_sha256": {path.name: sha(path) for path in tagged_model_files},
        "data_sha256": {getattr(config, name).name: digest for name, digest in inputs.items()},
        "draws": args.draws,
        "draw_seed_base": pilot.DRAW_SEED,
        "model_seed": model_args["seed"],
        "folds": 3,
        "preprocessing": "Fixed winsorized analysis panel; refit control imputation and scaling on each resample",
        "outer_and_inner_splits": "Grouped by original firm, including all repeated block copies",
    }
    if args.table9_roles:
        manifest["outer_and_inner_splits"] = (
            "Table 9 observation-level outer folds, encoder fit/validation order, "
            "and LassoCV folds fixed by original source row"
        )
        manifest["table9_roles_sha256"] = sha(args.table9_roles)
        manifest["source_sha256"][Path(engine.__file__).name] = sha(Path(engine.__file__))
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    update_manifest(output / "manifest.json", manifest)

    started = perf_counter()
    panel = pilot.load_panel(config).reset_index(drop=True)
    if len(panel) != 35254 or panel["stkcd"].nunique() != 4537 or panel.duplicated(["stkcd", "year"]).any():
        raise RuntimeError("Unexpected analysis panel.")
    if args.table9_roles:
        engine.start_worker(panel, model_args)
        engine.verify_reference_roles(args.table9_roles)
    baseline_path = output / "baseline.json"
    baseline = existing_draw(baseline_path, 0, role_key)
    if baseline is None:
        if not args.table9_roles:
            engine.start_worker(panel, model_args)
        baseline = engine.run_draw(0)
        validate_draw(baseline, 0, role_key)
        if baseline["rows"] != 35254 or baseline["distinct_original_firms"] != 4537:
            raise RuntimeError("The unresampled reference did not preserve the analysis panel.")
        if args.table9_roles:
            baseline["table9_verification"] = engine.verify_baseline(baseline, args.table9_check)
        write_json(baseline_path, baseline)
        print(f"BASELINE_READY {json.dumps(baseline)}", flush=True)
    if args.table9_roles:
        verification = engine.verify_baseline(baseline, args.table9_check)
        print(f"TABLE9_BASELINE_MATCHED {json.dumps(verification)}", flush=True)

    draw_paths = {index: output / f"draw_{index:04d}.json" for index in range(1, args.draws + 1)}
    complete = {index: existing_draw(path, index, role_key) for index, path in draw_paths.items()}
    outstanding = [index for index, result in complete.items() if result is None]
    completed = args.draws - len(outstanding)
    print(f"BOOTSTRAP_STARTED {completed}/{args.draws}; workers={args.workers}", flush=True)
    if outstanding:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn"),
            initializer=engine.start_worker, initargs=(panel, model_args),
        ) as pool:
            queue = iter(outstanding[args.workers:])
            active = {pool.submit(engine.run_draw, index): index for index in outstanding[:args.workers]}
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    index = active.pop(future)
                    result = future.result()
                    validate_draw(result, index, role_key)
                    write_json(draw_paths[index], result)
                    complete[index] = result
                    completed += 1
                    print(f"BOOTSTRAP_PROGRESS {completed}/{args.draws} draw={index} seconds={result['seconds']:.2f}", flush=True)
                    next_index = next(queue, None)
                    if next_index is not None:
                        active[pool.submit(engine.run_draw, next_index)] = next_index
    draws = pd.DataFrame(complete.values()).sort_values("draw")
    draws["bootstrap_t"] = (draws["estimate"] - baseline["estimate"]) / draws["cluster_se"]
    low_t, high_t = np.quantile(draws["bootstrap_t"], [0.025, 0.975])
    interval = [baseline["estimate"] - value * baseline["cluster_se"] for value in [high_t, low_t]]
    draws.to_csv(output / "draws.csv", index=False)
    summary = {
        "completed_draws": len(draws), "workers": args.workers, "current_session_wall_seconds": perf_counter() - started,
        "grouped_point_estimate": baseline["estimate"], "grouped_cluster_se": baseline["cluster_se"],
        "bootstrap_t_ci_95": interval, "se_of_bootstrap_estimates": draws["estimate"].std(ddof=1),
    }
    if args.table9_roles:
        summary["table9_point_estimate"] = summary.pop("grouped_point_estimate")
        summary["table9_cluster_se"] = summary.pop("grouped_cluster_se")
        summary["table9_verification"] = verification
    write_json(output / f"summary_{args.draws:04d}.json", summary)
    write_json(output / "summary.json", summary)
    print(f"BOOTSTRAP_COMPLETE {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
