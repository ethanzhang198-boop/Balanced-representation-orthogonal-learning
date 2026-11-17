"""Summarize saved benchmark replications without fitting models."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, rankdata, ttest_rel
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

METHODS = ["raw_x_dml", "plain_ft", "mlp_sinkhorn", "ft_mmd",
           "ft_sinkhorn", "gps", "drnet", "vcnet"]


def summarize(data):
    required = {"true_tau", "replication", "method_id", "status", "estimate", "abs_error"}
    if not required.issubset(data):
        raise ValueError(f"Missing columns: {sorted(required.difference(data.columns))}")
    if data.duplicated(["true_tau", "replication", "method_id"]).any():
        raise ValueError("Duplicate effect/replication/method records; merge chunks using global replication IDs.")
    ok = data.loc[data.status.eq("ok")].copy()
    if not np.isfinite(ok[["estimate", "true_tau", "abs_error"]].to_numpy(dtype=float)).all():
        raise ValueError("Successful results contain nonfinite estimates or errors.")
    if not np.allclose(ok.abs_error, np.abs(ok.estimate - ok.true_tau), rtol=1e-9, atol=1e-14):
        raise ValueError("Saved absolute errors do not match estimates and true effects.")
    performance, omnibus, ranks, pairs = [], [], [], []
    for (tau, method), records in data.groupby(["true_tau", "method_id"], sort=False):
        successful = records.loc[records.status.eq("ok")]
        errors = successful.estimate - tau
        n = len(successful)
        row = dict(tau=tau, method_id=method, n_success=n, n_failed=len(records)-n,
                   mean_estimate=successful.estimate.mean(), bias=errors.mean(),
                   bias_mcse=errors.std(ddof=1)/np.sqrt(n) if n else np.nan,
                   mae=errors.abs().mean(), rmse=np.sqrt(np.square(errors).mean()),
                   empirical_sd=successful.estimate.std(ddof=1))
        row["mean_se"] = successful["std_err"].mean() if "std_err" in successful else np.nan
        for metric in ["coverage", "reject_rate"]:
            if metric == "coverage" and {"ci_low", "ci_high"}.issubset(successful):
                valid = successful.dropna(subset=["ci_low", "ci_high"])
                values = valid.ci_low.le(tau) & valid.ci_high.ge(tau)
                row["mean_interval_length"] = (valid.ci_high-valid.ci_low).mean()
            elif metric == "reject_rate" and "p_value" in successful:
                values = successful.p_value.dropna().lt(0.05)
            else:
                values = pd.Series(dtype=float)
            row[metric + "_n"] = len(values)
            row[metric + "_count"] = int(values.sum()) if len(values) else np.nan
            row[metric] = values.mean() if len(values) else np.nan
            low, high = proportion_confint(int(values.sum()), len(values), method="wilson") if len(values) else (np.nan, np.nan)
            row[metric + "_wilson_low"], row[metric + "_wilson_high"] = low, high
        row["rejection_interpretation"] = "type_I_error" if tau == 0 else "power"
        performance.append(row)
    for tau, records in data.groupby("true_tau", sort=True):
        group = ok.loc[ok.true_tau.eq(tau)]
        matrix = group.pivot(index="replication", columns="method_id", values="abs_error")
        matrix = matrix.reindex(columns=METHODS).dropna()
        n, k = matrix.shape
        if n < 2:
            raise ValueError(f"At least two complete eight-method replications required for tau={tau}.")
        aligned = matrix.to_numpy() - matrix.to_numpy().mean(axis=1, keepdims=True)
        ranked = rankdata(aligned.ravel(), method="average").reshape(n, k)
        numerator = (k-1)*np.square(ranked.sum(axis=0)-n*(n*k+1)/2).sum()
        denominator = np.square(ranked-ranked.mean(axis=1, keepdims=True)).sum()
        statistic = float(numerator/denominator) if denominator > 0 else 0.0
        omnibus.append(dict(tau=tau, n_replications=n, n_excluded=records.replication.nunique()-n,
                            n_methods=k, statistic=statistic, df=k-1,
                            p_value=float(chi2.sf(statistic, k-1))))
        for method, mean_rank in zip(METHODS, ranked.mean(axis=0)):
            ranks.append(dict(tau=tau, method_id=method, mean_aligned_rank=mean_rank))
        for method in METHODS:
            if method == "ft_sinkhorn":
                continue
            paired = group.loc[group.method_id.isin(["ft_sinkhorn", method])].pivot(
                index="replication", columns="method_id", values="abs_error"
            ).reindex(columns=["ft_sinkhorn", method]).dropna()
            if len(paired) < 2:
                raise ValueError(f"Insufficient paired results for {method}, tau={tau}.")
            a, b = paired.ft_sinkhorn, paired[method]
            test = ttest_rel(a.to_numpy(), b.to_numpy())
            interval = test.confidence_interval(confidence_level=0.95)
            pairs.append(dict(tau=tau, competitor=method, n_pairs=len(paired),
                              mean_difference=float((a-b).mean()), ci95_low=float(interval.low),
                              ci95_high=float(interval.high), t_statistic=float(test.statistic),
                              df=len(paired)-1, p_two_sided=float(test.pvalue)))
    paired_table = pd.DataFrame(pairs)
    paired_table["holm_p_across_all_supplied_comparisons"] = multipletests(
        paired_table.p_two_sided, method="holm"
    )[1]
    return {"performance_summary": pd.DataFrame(performance),
            "friedman_aligned_rank_summary": pd.DataFrame(omnibus),
            "mean_friedman_aligned_ranks": pd.DataFrame(ranks),
            "paired_t_tests": paired_table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = pd.concat([pd.read_csv(path) for path in args.inputs], ignore_index=True)
    if "scenario" in data and data.scenario.nunique() != 1:
        raise ValueError("Analyze each data-generating scenario separately.")
    tables = summarize(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    print(tables["performance_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
