"""Empirical spatial strategy-equilibrium engine.

The engine estimates strategy interactions from the observed initial spatial
state only. Saved Real-ST terminal assignments are reserved for reconstruction
assessment, avoiding terminal-state leakage into the equilibrium dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


CANONICAL_STRATEGIES = (
    "attack",
    "dormant",
    "invade",
    "neutral",
    "proliferate",
    "resist",
    "support",
    "suppress",
)


@dataclass(frozen=True)
class DatasetState:
    name: str
    coordinates: np.ndarray
    spot_ids: tuple[str, ...]
    initial_labels: np.ndarray
    observed_final_labels: np.ndarray
    strategies: tuple[str, ...]
    source_group: str
    replication_type: str
    initial_hash: str


@dataclass(frozen=True)
class SimulationResult:
    labels: np.ndarray
    fractions: np.ndarray
    rounds: int
    converged: bool
    cycle_length: int
    terminal_change_fraction: float
    trajectory: tuple[tuple[float, ...], ...]


def _assignment_hash(assignments: dict[str, str]) -> str:
    payload = "\n".join(f"{key}\t{assignments[key]}" for key in sorted(assignments))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_dataset_state(
    root: Path,
    name: str,
    coordinates_path: str,
    history_path: str,
    source_group: str,
    replication_type: str,
) -> DatasetState:
    coords = pd.read_csv(root / coordinates_path, index_col=0)
    history = json.loads((root / history_path).read_text(encoding="utf-8"))
    if not history:
        raise ValueError(f"No iteration history for {name}")
    initial = {str(k): str(v) for k, v in history[0]["assignments"].items()}
    final = {str(k): str(v) for k, v in history[-1]["assignments"].items()}
    shared = [str(idx) for idx in coords.index if str(idx) in initial and str(idx) in final]
    if len(shared) < 2:
        raise ValueError(f"Insufficient shared spots for {name}")
    coords.index = coords.index.map(str)
    xy = coords.loc[shared, ["x", "y"]].to_numpy(dtype=float)
    strategies = tuple(strategy for strategy in CANONICAL_STRATEGIES if strategy in set(initial.values()) | set(final.values()))
    strategy_to_int = {strategy: idx for idx, strategy in enumerate(strategies)}
    initial_labels = np.array([strategy_to_int[initial[spot]] for spot in shared], dtype=np.int16)
    final_labels = np.array([strategy_to_int[final[spot]] for spot in shared], dtype=np.int16)
    return DatasetState(
        name=name,
        coordinates=xy,
        spot_ids=tuple(shared),
        initial_labels=initial_labels,
        observed_final_labels=final_labels,
        strategies=strategies,
        source_group=source_group,
        replication_type=replication_type,
        initial_hash=_assignment_hash(initial),
    )


def build_knn_graph(coordinates: np.ndarray, k: int) -> np.ndarray:
    n = len(coordinates)
    if n < 2:
        raise ValueError("At least two coordinates are required")
    effective_k = min(max(1, int(k)), n - 1)
    tree = cKDTree(coordinates)
    _, indices = tree.query(coordinates, k=effective_k + 1)
    return np.asarray(indices[:, 1:], dtype=np.int32)


def strategy_fractions(labels: np.ndarray, n_strategies: int) -> np.ndarray:
    return np.bincount(labels, minlength=n_strategies).astype(float) / max(1, len(labels))


def jensen_shannon_distance(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = left / max(left.sum(), 1e-12)
    right = right / max(right.sum(), 1e-12)
    midpoint = 0.5 * (left + right)

    def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        mask = p > 0
        return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], 1e-12))))

    return float(np.sqrt(max(0.0, 0.5 * kl_divergence(left, midpoint) + 0.5 * kl_divergence(right, midpoint))))


def normalized_entropy(fractions: np.ndarray) -> float:
    fractions = np.asarray(fractions, dtype=float)
    positive = fractions[fractions > 0]
    if len(positive) <= 1:
        return 0.0
    return float(-np.sum(positive * np.log(positive)) / np.log(len(fractions)))


class EmpiricalSpatialEquilibriumModel:
    """Estimate data-anchored interactions and simulate counterfactual equilibria."""

    def __init__(
        self,
        state: DatasetState,
        k: int = 6,
        memory_weight: float = 0.6,
        interaction_weight: float = 0.5,
        laplace: float = 0.5,
    ) -> None:
        self.state = state
        self.k = int(k)
        self.memory_weight = float(memory_weight)
        self.interaction_weight = float(interaction_weight)
        self.neighbors = build_knn_graph(state.coordinates, self.k)
        self.n_strategies = len(state.strategies)
        self.interaction_matrix = self._estimate_interactions(state.initial_labels, laplace)

    def _estimate_interactions(self, labels: np.ndarray, laplace: float) -> np.ndarray:
        neighbor_labels = labels[self.neighbors]
        counts = np.full((self.n_strategies, self.n_strategies), float(laplace), dtype=float)
        for source in range(self.n_strategies):
            source_neighbors = neighbor_labels[labels == source]
            if source_neighbors.size:
                counts[source] += np.bincount(source_neighbors.ravel(), minlength=self.n_strategies)
        conditional = counts / counts.sum(axis=1, keepdims=True)
        global_frequency = strategy_fractions(labels, self.n_strategies)
        expected = np.maximum(global_frequency[None, :], 1e-8)
        enrichment = np.log((conditional + 1e-8) / expected)
        enrichment -= enrichment.mean(axis=1, keepdims=True)
        return np.clip(enrichment, -2.5, 2.5).astype(np.float32)

    def _neighbor_fractions(
        self,
        labels: np.ndarray,
        mode: str,
        neighbors: np.ndarray,
    ) -> np.ndarray:
        if mode == "no_interaction":
            return np.zeros((len(labels), self.n_strategies), dtype=np.float32)
        if mode == "no_spatial":
            global_fraction = strategy_fractions(labels, self.n_strategies)
            return np.repeat(global_fraction[None, :], len(labels), axis=0).astype(np.float32)
        neighbor_labels = labels[neighbors]
        return np.stack(
            [(neighbor_labels == idx).mean(axis=1) for idx in range(self.n_strategies)],
            axis=1,
        ).astype(np.float32)

    def simulate(
        self,
        initial_labels: np.ndarray | None = None,
        strategy_bias: dict[str, float] | None = None,
        max_rounds: int = 40,
        mode: str = "spatial",
        random_seed: int = 0,
    ) -> SimulationResult:
        labels = np.asarray(initial_labels if initial_labels is not None else self.state.initial_labels, dtype=np.int16).copy()
        if len(labels) != len(self.state.initial_labels):
            raise ValueError("Initial labels must match the dataset size")
        bias = np.zeros(self.n_strategies, dtype=np.float32)
        for strategy, value in (strategy_bias or {}).items():
            if strategy in self.state.strategies:
                bias[self.state.strategies.index(strategy)] = float(value)
        if mode == "static":
            fractions = strategy_fractions(labels, self.n_strategies)
            return SimulationResult(labels, fractions, 0, True, 0, 0.0, (tuple(fractions),))

        run_anchor_utility = np.zeros((len(labels), self.n_strategies), dtype=np.float32)
        run_anchor_utility[np.arange(len(labels)), labels] = self.memory_weight

        neighbors = self.neighbors
        if mode == "random_edges":
            rng = np.random.default_rng(random_seed)
            neighbors = rng.integers(0, len(labels), size=self.neighbors.shape, dtype=np.int32)

        seen: dict[bytes, int] = {labels.tobytes(): 0}
        trajectory: list[tuple[float, ...]] = [tuple(strategy_fractions(labels, self.n_strategies))]
        terminal_change = 0.0
        for round_index in range(1, int(max_rounds) + 1):
            neighbor_fraction = self._neighbor_fractions(labels, mode, neighbors)
            if mode == "no_interaction":
                utility = run_anchor_utility + bias[None, :]
            else:
                utility = run_anchor_utility + self.interaction_weight * (neighbor_fraction @ self.interaction_matrix.T) + bias[None, :]
            utility[np.arange(len(labels)), labels] += 1e-7
            new_labels = np.argmax(utility, axis=1).astype(np.int16)
            terminal_change = float(np.mean(new_labels != labels))
            labels = new_labels
            fractions = strategy_fractions(labels, self.n_strategies)
            trajectory.append(tuple(fractions))
            if terminal_change == 0.0:
                return SimulationResult(labels, fractions, round_index, True, 0, terminal_change, tuple(trajectory))
            key = labels.tobytes()
            if key in seen:
                cycle_length = round_index - seen[key]
                return SimulationResult(labels, fractions, round_index, False, cycle_length, terminal_change, tuple(trajectory))
            seen[key] = round_index
        fractions = strategy_fractions(labels, self.n_strategies)
        return SimulationResult(labels, fractions, int(max_rounds), False, 0, terminal_change, tuple(trajectory))

    def perturb_labels(self, labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        perturbed = np.asarray(labels, dtype=np.int16).copy()
        n_change = int(round(len(labels) * float(fraction)))
        if n_change <= 0:
            return perturbed
        indices = rng.choice(len(labels), size=min(n_change, len(labels)), replace=False)
        offsets = rng.integers(1, self.n_strategies, size=len(indices))
        perturbed[indices] = (perturbed[indices] + offsets) % self.n_strategies
        return perturbed

    def center_mask(self, quantile: float = 0.6) -> np.ndarray:
        centroid = self.state.coordinates.mean(axis=0)
        distance = np.linalg.norm(self.state.coordinates - centroid, axis=1)
        return distance <= np.quantile(distance, quantile)


def composition_distance_matrix(compositions: Iterable[np.ndarray]) -> np.ndarray:
    rows = [np.asarray(row, dtype=float) for row in compositions]
    matrix = np.zeros((len(rows), len(rows)), dtype=float)
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            value = jensen_shannon_distance(rows[left], rows[right])
            matrix[left, right] = value
            matrix[right, left] = value
    return matrix


def greedy_basin_labels(compositions: Iterable[np.ndarray], threshold: float = 0.08) -> np.ndarray:
    rows = [np.asarray(row, dtype=float) for row in compositions]
    representatives: list[np.ndarray] = []
    assignments: list[int] = []
    for row in rows:
        assigned = None
        for index, representative in enumerate(representatives):
            if jensen_shannon_distance(row, representative) <= threshold:
                assigned = index
                break
        if assigned is None:
            representatives.append(row)
            assigned = len(representatives) - 1
        assignments.append(assigned)
    return np.asarray(assignments, dtype=int)
