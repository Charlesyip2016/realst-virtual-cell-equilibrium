from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.equilibrium_engine import (  # noqa: E402
    DatasetState,
    EmpiricalSpatialEquilibriumModel,
    build_knn_graph,
    greedy_basin_labels,
    jensen_shannon_distance,
)


class EquilibriumEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        coordinates = np.array([[x, y] for y in range(4) for x in range(4)], dtype=float)
        initial = np.array([0] * 8 + [1] * 8, dtype=np.int16)
        self.state = DatasetState(
            name="fixture",
            coordinates=coordinates,
            spot_ids=tuple(f"s{idx}" for idx in range(16)),
            initial_labels=initial,
            observed_final_labels=initial.copy(),
            strategies=("attack", "proliferate"),
            source_group="fixture",
            replication_type="test",
            initial_hash="fixture",
        )

    def test_knn_graph_has_stable_shape(self) -> None:
        graph = build_knn_graph(self.state.coordinates, 4)
        self.assertEqual(graph.shape, (16, 4))
        self.assertFalse(np.any(graph == np.arange(16)[:, None]))

    def test_simulation_is_deterministic(self) -> None:
        model = EmpiricalSpatialEquilibriumModel(self.state, k=4)
        first = model.simulate(strategy_bias={"attack": 0.2})
        second = model.simulate(strategy_bias={"attack": 0.2})
        np.testing.assert_array_equal(first.labels, second.labels)
        np.testing.assert_allclose(first.fractions, second.fractions)

    def test_positive_bias_does_not_reduce_target_fraction(self) -> None:
        model = EmpiricalSpatialEquilibriumModel(self.state, k=4)
        negative = model.simulate(strategy_bias={"attack": -0.5})
        positive = model.simulate(strategy_bias={"attack": 0.5})
        self.assertGreaterEqual(positive.fractions[0], negative.fractions[0])

    def test_distances_and_basin_clustering(self) -> None:
        self.assertAlmostEqual(jensen_shannon_distance(np.array([0.5, 0.5]), np.array([0.5, 0.5])), 0.0)
        labels = greedy_basin_labels(
            [np.array([0.9, 0.1]), np.array([0.88, 0.12]), np.array([0.1, 0.9])],
            threshold=0.08,
        )
        self.assertEqual(labels[0], labels[1])
        self.assertNotEqual(labels[0], labels[2])


if __name__ == "__main__":
    unittest.main()

