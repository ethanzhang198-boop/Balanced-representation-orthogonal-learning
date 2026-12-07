# BROL-DML reproducibility code

This repository contains the code for the BROL-DML analyses and their shared
utilities.

## Repository structure

- `scripts/exp01_semisynthetic_continuous_benchmark_50rep.py` runs the
  transport-based semi-synthetic stress test (Appendix C).
- `scripts/exp01_quadratic_benchmark_50rep.py` runs the quadratic-response
  benchmark with randomized continuous exposure (Section 4), using the same
  eight estimators and training settings.
- `scripts/exp01_benchmark_statistics.py` summarizes saved replications,
  including coverage, rejection rates, Wilson intervals, aligned ranks, and
  paired absolute-error comparisons.
- `scripts/exp02_empirical_core_ablation_full_crossfit.py` runs the
  representation-specification stability analysis.
- `scripts/exp03_representation_support_diagnostics.py` runs the
  representation-support diagnostics.
- `scripts/exp04_treatment_margin_decomposition.py` runs the treatment-margin
  and temporal specifications.
- `scripts/exp05_orthogonal_rcs_dose_response.py` runs the orthogonal
  restricted-cubic-spline dose-response diagnostic.
- `scripts/exp06_within_year_permutation_placebo.py` runs the full-crossfit
  diagnostics and within-year permutation analysis.
- `scripts/exp07_loss_weight_sensitivity.py` runs the loss-weight settings
  reported in Appendix B and summarizes HC3 and firm-clustered inference.
- `scripts/exp08_firm_clustered_inference.py` computes HC3 and firm-clustered
  inference from the saved empirical out-of-fold predictions.
- `scripts/_support/` contains shared implementation modules used by the
  experiment entry points.
- `src/` contains shared configuration, data preparation, causal-analysis,
  and output utilities.

## Environment

The code was tested with Python 3.11.15. Install the pinned dependencies with:

```powershell
python -m pip install -r requirements.txt
```

## Running the experiments

Run commands from the repository root:

```powershell
python scripts/exp01_semisynthetic_continuous_benchmark_50rep.py
python scripts/exp02_empirical_core_ablation_full_crossfit.py
python scripts/exp04_treatment_margin_decomposition.py
python scripts/exp05_orthogonal_rcs_dose_response.py
python scripts/exp06_within_year_permutation_placebo.py
python scripts/exp03_representation_support_diagnostics.py --analysis common-x
python scripts/exp03_representation_support_diagnostics.py --analysis k100
```

`exp01`, `exp04`, `exp05`, and the shared support pipeline use the exp02 core
implementation. Run exp02 before exp05 when the linear-comparator output is
needed. The exp03 diagnostics use outputs created by exp06; run its common-X
diagnostic before the k100 diagnostic because k100 uses its fold coordinates.

Generated files are written under `outputs/`.

## Quadratic benchmark and transport stress test

Each effect setting uses 50 replications. The quadratic benchmark uses
`210000000 + 10000*r` for replication `r=1,...,50`; the transport stress test
uses `60000000 + 10000*r`. Within each design, the two effect settings share
disturbances and folds and are summarized separately.

```powershell
python scripts/exp01_quadratic_benchmark_50rep.py --true-tau 0 --output-name exp01_quadratic_benchmark_tau0
python scripts/exp01_quadratic_benchmark_50rep.py --true-tau 0.2 --output-name exp01_quadratic_benchmark_tau0p2
python scripts/exp01_semisynthetic_continuous_benchmark_50rep.py --true-tau 0 --output-name exp01_transport_tau0
python scripts/exp01_semisynthetic_continuous_benchmark_50rep.py --true-tau 0.2 --output-name exp01_transport_tau0p2
python scripts/exp01_benchmark_statistics.py --inputs outputs/exp01_quadratic_benchmark_tau0/replication_results.csv outputs/exp01_quadratic_benchmark_tau0p2/replication_results.csv --output-dir outputs/exp01_quadratic_statistics
python scripts/exp01_benchmark_statistics.py --inputs outputs/exp01_transport_tau0/replication_results.csv outputs/exp01_transport_tau0p2/replication_results.csv --output-dir outputs/exp01_transport_statistics
```

The quadratic design uses the prepared Size, Lev, and ROA covariates to
construct the quadratic outcome score. Exposure is randomized independently
of those covariates. It is evaluated separately from the transport design.

The statistics script reads existing results and does not train models.
Aligned ranks are computed jointly over all complete replication-by-method
cells within each effect setting, after subtracting each replication's mean
absolute error. Paired tests report BROL minus comparator absolute error,
two-sided paired t-test p-values, and pointwise 95% t intervals. The manuscript
reports unadjusted comparisons; a separate column contains Holm-adjusted
p-values across all comparisons supplied to the script.

## Weight sensitivity and firm-clustered inference

```powershell
python scripts/exp07_loss_weight_sensitivity.py
python scripts/exp07_loss_weight_sensitivity.py --summarize-only
python scripts/exp08_firm_clustered_inference.py
```

Run exp02 before exp07 to provide the original FT-Sinkhorn reference outputs.
The reference and the same-hardware default rerun are kept as separate rows.
The local grid halves or doubles the treatment-prediction or balance weight
one at a time. The settings `joint_A` through `joint_D` correspond to joint
settings A–D in Appendix B and use `(outcome, treatment, balance)` weights
`(2, 0.10, 0.05)`, `(2, 0.10, 0.03)`, `(3, 0.10, 0.05)`, and
`(1, 0.60, 0.20)`. The stability weight is 0.02 throughout. Settings may be
run individually with `--settings`; completed fits can be summarized without
retraining using `--summarize-only` and the same setting list.

Run exp04 before exp08. Clustered covariance is calculated by firm with the
finite-sample covariance correction and asymptotic normal p-values
(`use_t=False`), retaining the saved predictions and point estimates.

## Third-round inference and figures

Place the licensed input workbooks specified in `src/config.py` in `data/`.
Run exp02, exp04, exp05, and exp06 to produce the local inputs below, or use the
corresponding archived runs. The scripts use the original observation-level
cross-fitting roles. In the firm-pairs bootstrap, firms are drawn with
replacement and all observations for each selected firm are carried into the
resample. Every copy of an observation inherits its original fitting and
validation roles. The reported interval is the 95% bootstrap-t interval,
studentized using firm-clustered standard errors.

Generate the local reference files from exp04 and recompute the ablation
inference (Table 5), the spline Wald test (Section 6.2), effect magnitudes
(Table 10), and placebo statistics (Section 6.3 and Table 12).

```sh
python scripts/exp08_firm_clustered_inference.py --write-bootstrap-reference --output-dir outputs/revision2_m2_cluster_inference
python scripts/revision3_statistical_updates.py
```

The BROL refits used Python 3.11.15, PyTorch 2.11.0 with CUDA 12.8, and an
effective CUDA device size of 26 multiprocessors. On the RTX 4090 D installation
used for the revision, the MPS wrapper checks that this launch geometry
matches the original. Use the same verified environment for the BROL
preflight and bootstrap. The Table 9 reference check compares archived
nuisance predictions and retrained estimates at the manuscript's precision.

```sh
ref=outputs/revision2_m2_cluster_inference
run=outputs/revision3_table9_firm_bootstrap_299
bash scripts/run_brol_cloud_mps26.sh python scripts/revision3_torch_version_check.py --reference "$ref" --output "$run/table9_check.json" --environment-output "$run/environment.json"
bash scripts/run_brol_cloud_mps26.sh python scripts/revision3_firm_bootstrap.py --table9-check "$run/table9_check.json" --environment "$run/environment.json" --table9-roles "$ref/baseline_continuous_brol_ft_sinkhorn_oof.csv" --output "$run/results" --draws 299
python scripts/revision3_table9_raw_x_bootstrap.py --brol-results "$run/results" --table9-results "$ref/clustered_results.csv" --raw-x-oof "$ref/baseline_continuous_raw_x_oof.csv" --output outputs/revision3_table9_raw_x_bootstrap_299/results
python scripts/revision3_table9_ols_bootstrap.py
```

Table 11 uses the extensive and intensive margins, each with Raw-X DML and
BROL-DML. The preflight verifies the four reference coefficients and the run
then produces 299 draws per specification. The two methods share the same
firm draws within each margin.

```sh
bash scripts/run_brol_cloud_mps26.sh python scripts/revision3_table11_firm_bootstrap.py preflight --reference "$ref"
bash scripts/run_brol_cloud_mps26.sh python scripts/revision3_table11_firm_bootstrap.py run --reference "$ref"
```

Figure 4 can be rendered with pointwise firm-clustered intervals and the
clustered joint Wald test using saved spline residuals. Figure 5 uses the
100 saved placebo estimates. Both figure scripts require Times New Roman
to be installed on the system. Use `--run-dir` to point to an archived
run with a different directory layout.

```sh
python scripts/revision3_plot_rcs.py
python scripts/revision3_plot_placebo.py
```
