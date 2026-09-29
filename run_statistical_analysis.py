#!/usr/bin/env python
"""Generate paired uncertainty summaries for equilibrium benchmarks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


HERE = Path(__file__).resolve().parent


def bootstrap_mean_ci(values: np.ndarray, seed: int = 20260711, replicates: int = 5000) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(replicates, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=float)
    low, high = bootstrap_mean_ci(values)
    if len(values) and np.any(values != 0):
        test = wilcoxon(values, alternative="two-sided", zero_method="wilcox")
        statistic = float(test.statistic)
        p_value = float(test.pvalue)
    else:
        statistic = 0.0
        p_value = 1.0
    return {
        "n_pairs": len(values),
        "mean_paired_difference": float(values.mean()) if len(values) else 0.0,
        "bootstrap_ci_low": low,
        "bootstrap_ci_high": high,
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value": p_value,
    }


def real_benchmark_rows(table_dir: Path) -> list[dict]:
    frame = pd.read_csv(table_dir / "benchmark_equilibrium_recovery.csv")
    recovery = frame[frame["benchmark"].str.endswith("_recovery")].copy()
    recovery["replicate"] = recovery.groupby(["dataset", "benchmark"], sort=False).cumcount()
    spatial = recovery[recovery["benchmark"] == "spatial_recovery"]
    rows: list[dict] = []
    for comparator in [
        "static_recovery",
        "no_spatial_recovery",
        "no_interaction_recovery",
        "random_edges_recovery",
        "permuted_strategy_labels_recovery",
    ]:
        other = recovery[recovery["benchmark"] == comparator]
        # Null models may intentionally use a separate seed stream. Pair the
        # pre-specified runs by their within-dataset replicate index.
        merged = spatial.merge(other, on=["dataset", "replicate"], suffixes=("_spatial", "_comparator"))
        if merged.empty:
            raise ValueError(f"No paired real-data runs found for {comparator}")
        differences = merged["exact_recovery_to_control_spatial"].to_numpy() - merged["exact_recovery_to_control_comparator"].to_numpy()
        rows.append(
            {
                "analysis": "real_equilibrium_recovery",
                "stratum": "all_executable_runs",
                "method": "spatial_recovery",
                "comparator": comparator,
                "metric": "exact_recovery_to_control",
                **paired_summary(differences),
            }
        )
    return rows


def synthetic_benchmark_rows(output_dir: Path) -> list[dict]:
    frame = pd.read_csv(output_dir / "synthetic_benchmark" / "synthetic_equilibrium_recovery.csv")
    rows: list[dict] = []
    for perturbation, stratum in frame.groupby("perturbation_fraction"):
        spatial = stratum[stratum["method"] == "spatial_game"]
        for comparator in ["majority_vote", "static", "no_spatial", "random_edges"]:
            other = stratum[stratum["method"] == comparator]
            keys = ["layout", "equilibrium_noise", "perturbation_fraction", "seed"]
            merged = spatial.merge(other, on=keys, suffixes=("_spatial", "_comparator"))
            differences = merged["exact_recovery_fraction_spatial"].to_numpy() - merged["exact_recovery_fraction_comparator"].to_numpy()
            rows.append(
                {
                    "analysis": "synthetic_planted_recovery",
                    "stratum": f"perturbation_{perturbation:.2f}",
                    "method": "spatial_game",
                    "comparator": comparator,
                    "metric": "exact_recovery_fraction",
                    **paired_summary(differences),
                }
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    table_dir = output_dir / "tables"
    rows = real_benchmark_rows(table_dir) + synthetic_benchmark_rows(output_dir)
    frame = pd.DataFrame(rows)
    frame.to_csv(table_dir / "statistical_inference_summary.csv", index=False)

    lines = [
        "# Statistical Inference Summary",
        "",
        "Paired differences use pre-specified within-dataset replicate runs for real-data recovery and matched layout/noise/seed runs for planted recovery. Confidence intervals are nonparametric bootstrap intervals over paired differences.",
        "",
        "| Analysis | Stratum | Comparator | n | Mean difference | 95% CI | Wilcoxon p |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['analysis']} | {row['stratum']} | {row['comparator']} | {row['n_pairs']} | "
            f"{row['mean_paired_difference']:.4f} | [{row['bootstrap_ci_low']:.4f}, {row['bootstrap_ci_high']:.4f}] | "
            f"{row['wilcoxon_p_value']:.4g} |"
        )
    lines.extend(
        [
            "",
            "These tests quantify computational recovery across matched perturbation runs. They do not turn spots, seeds, or synthetic scenarios into independent patient samples.",
            "",
        ]
    )
    (output_dir / "STATISTICAL_INFERENCE_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"statistical_inference rows={len(frame)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
