from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_synthetic_benchmark import grid_coordinates, majority_vote, planted_labels  # noqa: E402
from src.equilibrium_engine import build_knn_graph  # noqa: E402


class SyntheticBenchmarkTests(unittest.TestCase):
    def test_all_layouts_have_expected_size_and_multiple_strategies(self) -> None:
        for layout in ["core_periphery", "stripes", "patches", "mixed_ecology"]:
            labels = planted_labels(layout, size=20)
            self.assertEqual(len(labels), 400)
            self.assertGreaterEqual(len(np.unique(labels)), 3)

    def test_majority_vote_is_deterministic(self) -> None:
        coordinates = grid_coordinates(size=12)
        labels = planted_labels("patches", size=12)
        neighbors = build_knn_graph(coordinates, 4)
        np.testing.assert_array_equal(
            majority_vote(labels, neighbors),
            majority_vote(labels, neighbors),
        )


if __name__ == "__main__":
    unittest.main()

