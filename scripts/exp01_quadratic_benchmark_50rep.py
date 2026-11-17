"""Quadratic-response benchmark with randomized continuous exposure."""
from __future__ import annotations

import sys
import numpy as np
from scipy.special import ndtr

import exp01_semisynthetic_continuous_benchmark_50rep as benchmark


build_transport_design = benchmark.build_dgp_design
parse_transport_args = benchmark.parse_args


def build_design(X_all, feature_names, sample_size, scenario_seed):
    design = build_transport_design(X_all, feature_names, sample_size, scenario_seed)
    names = ["Size", "Lev", "ROA"]
    indices = np.asarray([benchmark.CORE.Config().controls.index(name) for name in names])
    return benchmark.DGPDesign(
        design.sample_indices, indices, names, design.x_mean, design.x_sd
    )


def make_sample(X_input, design, replication_seed, true_tau,
                confounding_scale, outcome_noise_sd):
    if not np.isclose(confounding_scale, 0.3) or not np.isclose(outcome_noise_sd, 0.2):
        raise ValueError("The quadratic benchmark uses signal scale 0.3 and noise SD 0.2.")
    X = np.asarray(X_input, dtype=np.float64)[design.sample_indices]
    z = benchmark.standardized_design_matrix(X, design)[:, design.scenario_feature_indices]
    standardize = benchmark.standardized_score
    g = standardize(0.7 * z[:, 0] + 0.3 * z[:, 1])
    q = standardize(z[:, 2])
    q = standardize(q - np.dot(q, g) / np.dot(g, g) * g)
    h = standardize(0.7 * standardize(g * g) + 0.3 * q)
    rng = np.random.default_rng(replication_seed)
    eps_d, eps_y = rng.normal(size=len(X)), rng.normal(size=len(X))
    treatment = np.clip(ndtr(eps_d), 1e-4, 1 - 1e-4)
    outcome = true_tau * treatment + 0.3 * h + 0.2 * eps_y
    diagnostics = {
        "scenario": "quadratic_randomized_exposure",
        "replication_seed": int(replication_seed), "true_tau": float(true_tau),
        "n": len(X), "p": X.shape[1], "kappa": 0.0,
        "transport_applied": False, "randomized_exposure": True,
        "confounding_scale": 0.3, "outcome_noise_sd": 0.2,
        "corr_g_h": float(np.corrcoef(g, h)[0, 1]),
        "corr_D_h": float(np.corrcoef(treatment, h)[0, 1]),
    }
    return X.astype(np.float32), outcome, treatment, diagnostics


def parse_args():
    defaults = {"--seed": "210000000", "--confounding-scale": "0.3",
                "--output-name": "exp01_quadratic_benchmark_tau0p2"}
    supplied = {value.split("=", 1)[0] for value in sys.argv[1:]}
    for flag, value in defaults.items():
        if flag not in supplied:
            sys.argv.extend([flag, value])
    return parse_transport_args()


def main():
    benchmark.SCRIPT_VERSION = "QUADRATIC_RANDOMIZED_EXPOSURE_50REP"
    benchmark.SCENARIO_ID = "quadratic_randomized_exposure"
    benchmark.SCENARIO_METADATA = {
        "id": benchmark.SCENARIO_ID, "scenario_type": "quadratic_response",
        "covariate_transform": "none", "kappa": 0.0,
        "randomized_exposure": True,
        "generating_covariates": ["Size", "Lev", "ROA"],
    }
    benchmark.TREATMENT_EQUATION = "D=clip(Phi(eps_D),1e-4,1-1e-4)"
    benchmark.build_dgp_design = build_design
    benchmark.make_semisynthetic_sample = make_sample
    benchmark.parse_args = parse_args
    benchmark.main()


if __name__ == "__main__":
    main()
