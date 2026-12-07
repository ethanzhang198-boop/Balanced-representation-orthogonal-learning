"""Compute Table 9 OLS bootstrap-t intervals on its existing firm-block draws."""

from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import statsmodels.api as sm

from exp08_firm_clustered_inference import compare_fit
import revision3_table9_bootstrap_folds as roles


pilot = roles.pilot
OUTPUTS = pilot.ROOT / "outputs"
BROL = OUTPUTS / "revision3_table9_firm_bootstrap_299/results"
RAW_X = OUTPUTS / "revision3_table9_raw_x_bootstrap_299/results"
REFERENCE = OUTPUTS / "revision2_m2_cluster_inference/clustered_results.csv"
OUTPUT = OUTPUTS / "revision3_table9_ols_bootstrap_299"
NUMERIC_PACKAGES = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "sklearn": "scikit-learn", "statsmodels": "statsmodels", "openpyxl": "openpyxl",
}
COUNT = 299


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_inputs(config):
    raw_manifest = read_json(RAW_X / "manifest.json")
    if raw_manifest["brol_manifest_sha256"] != sha(BROL / "manifest.json"):
        raise RuntimeError("The archived Raw-X and BROL runs have different provenance.")
    if raw_manifest["draws"] != COUNT or raw_manifest["draw_seed_base"] != pilot.DRAW_SEED:
        raise RuntimeError("The archived Table 9 sampling protocol differs.")
    if raw_manifest["table9_results_sha256"] != sha(REFERENCE):
        raise RuntimeError("The archived Table 9 estimates differ.")
    for module in (roles, pilot):
        source = Path(module.__file__)
        if raw_manifest["source_sha256"][source.name] != sha(source):
            raise RuntimeError(f"The Table 9 sampling source changed: {source.name}")
    data_hashes = {key: sha(getattr(config, key)) for key in raw_manifest["data_sha256"]}
    if data_hashes != raw_manifest["data_sha256"]:
        raise RuntimeError("The Table 9 input workbooks differ.")
    software = {"python": platform.python_version(),
                **{key: version(package) for key, package in NUMERIC_PACKAGES.items()}}
    if software != raw_manifest["software"]:
        raise RuntimeError(f"The local numerical environment differs from Table 9: {software}")
    return data_hashes, software


def verify_resample(draw, sample):
    counts = {
        "rows": len(sample), "drawn_firm_blocks": int(sample["bootstrap_block"].nunique()),
        "distinct_original_firms": int(sample["stkcd"].nunique()),
    }
    for directory in (RAW_X, BROL):
        path = directory / ("baseline.json" if draw == 0 else f"draw_{draw:04d}.json")
        other = read_json(path)
        if any(other[key] != value for key, value in counts.items()):
            raise RuntimeError(f"Draw {draw} disagrees with {directory.parent.name}: {counts}")
    fingerprint = sha256(sample[[roles.SOURCE_ROW, "bootstrap_block"]].to_numpy("<i8").tobytes())
    return {**counts, "sample_sha256": fingerprint.hexdigest()}


def fit_draw(draw, config):
    sample = pilot.sample_panel(draw).sort_values(roles.SOURCE_ROW, kind="stable")
    counts = verify_resample(draw, sample)
    bundle = pilot.prepare_dataset(config, df=sample)
    ordered = pd.concat([bundle[name] for name in ("train_df", "valid_df", "test_df")])
    groups = ordered["bootstrap_block"].to_numpy()
    x, y, d = (np.asarray(bundle[name], dtype=float) for name in ("x_all", "y_all", "t_all"))
    if draw == 0:
        baseline = compare_fit(y, d, groups, X=x)
        return {**counts, **baseline}
    design = sm.add_constant(np.column_stack([d, x]), has_constant="add")
    fit = sm.OLS(y, design).fit(
        cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True}, use_t=False,
    )
    estimate, se = float(fit.params[1]), float(fit.bse[1])
    if not np.isfinite([estimate, se]).all() or se <= 0:
        raise RuntimeError(f"Draw {draw} did not produce a usable OLS estimate and standard error.")
    return {"draw": draw, **counts, "estimate": estimate, "cluster_se": se}


def main():
    start = perf_counter()
    config = pilot.Config()
    data, software = verify_inputs(config)
    model_args = read_json(pilot.CONFIG_FILE)["args"]
    roles.start_worker(pilot.load_panel(config).reset_index(drop=True), model_args)
    baseline = fit_draw(0, config)
    expected = pd.read_csv(REFERENCE).query("specification == 'baseline_continuous' and method == 'OLS'")
    if len(expected) != 1:
        raise RuntimeError("Expected one archived OLS result for the Table 9 continuous specification.")
    reference = expected.iloc[0]
    checked = [
        "n", "firms", "estimate", "hc3_se", "hc3_p", "hc3_ci_low", "hc3_ci_high",
        "cluster_se", "cluster_p", "cluster_ci_low", "cluster_ci_high",
    ]
    np.testing.assert_allclose([baseline[key] for key in checked],
                               [float(reference[key]) for key in checked], rtol=0, atol=1e-10)
    print(f"OLS baseline verified: {baseline['estimate']:.10f}, clustered SE {baseline['cluster_se']:.10f}",
          flush=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "analysis": "Table 9 OLS continuous coefficient, firm-pairs bootstrap-t",
        "draws": COUNT, "draw_seed_base": pilot.DRAW_SEED, "software": software, "data_sha256": data,
        "raw_x_manifest_sha256": sha(RAW_X / "manifest.json"),
        "brol_manifest_sha256": sha(BROL / "manifest.json"), "table9_results_sha256": sha(REFERENCE),
        "code_sha256": {source.name: sha(source) for source in (
            Path(__file__), Path(roles.__file__), Path(pilot.__file__), pilot.ROOT / "src/data_utils.py",
        )},
    }
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise RuntimeError("The current run differs from the recorded OLS bootstrap manifest.")
    write_json(manifest_path, manifest)
    write_json(OUTPUT / "baseline.json", baseline)
    results = []
    for index in range(1, COUNT + 1):
        results.append(fit_draw(index, config))
        if index % 100 == 0 or index == COUNT:
            print(f"Completed {index}/{COUNT} draws", flush=True)
    draws = pd.DataFrame(results)
    theta, se = baseline["estimate"], baseline["cluster_se"]
    draws["bootstrap_t"] = (draws["estimate"] - theta) / draws["cluster_se"]
    low, high = np.quantile(draws["bootstrap_t"], [.025, .975])
    draws.to_csv(OUTPUT / "draws.csv", index=False)
    summary = {
        "status": "verified", "draws_verified": len(draws),
        "baseline_agrees_with_table9": True, "sample_counts_match_both_dml_runs": True,
        "table9_point_estimate": theta, "table9_cluster_se": se,
        "bootstrap_estimate_sd": float(draws["estimate"].std(ddof=1)),
        "bootstrap_t_ci_95": [float(theta - high * se), float(theta - low * se)],
        "wall_seconds": perf_counter() - start,
    }
    write_json(OUTPUT / "acceptance.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
