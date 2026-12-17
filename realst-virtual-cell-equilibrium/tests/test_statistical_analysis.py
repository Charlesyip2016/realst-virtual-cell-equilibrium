from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_statistical_analysis import bootstrap_mean_ci, paired_summary, real_benchmark_rows  # noqa: E402


class StatisticalAnalysisTests(unittest.TestCase):
    def test_bootstrap_interval_is_deterministic_and_ordered(self) -> None:
        first = bootstrap_mean_ci(np.array([0.1, 0.2, 0.3]))
        second = bootstrap_mean_ci(np.array([0.1, 0.2, 0.3]))
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])

    def test_paired_summary_reports_positive_mean(self) -> None:
        summary = paired_summary(np.array([0.1, 0.2, 0.3]))
        self.assertAlmostEqual(summary["mean_paired_difference"], 0.2)
        self.assertEqual(summary["n_pairs"], 3)

    def test_real_benchmark_pairs_independent_seed_streams(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            table_dir = Path(tmp)
            rows = []
            for dataset in ["a", "b"]:
                for seed, value in [(7, 0.9), (11, 0.8)]:
                    rows.append({"dataset": dataset, "benchmark": "spatial_recovery", "seed": seed,
                                 "exact_recovery_to_control": value})
                for benchmark in ["static_recovery", "no_spatial_recovery", "no_interaction_recovery",
                                  "random_edges_recovery", "permuted_strategy_labels_recovery"]:
                    for seed, value in [(71, 0.2), (83, 0.3)]:
                        rows.append({"dataset": dataset, "benchmark": benchmark, "seed": seed,
                                     "exact_recovery_to_control": value})
            pd.DataFrame(rows).to_csv(table_dir / "benchmark_equilibrium_recovery.csv", index=False)
            results = real_benchmark_rows(table_dir)
            self.assertTrue(all(row["n_pairs"] == 4 for row in results))


if __name__ == "__main__":
    unittest.main()
