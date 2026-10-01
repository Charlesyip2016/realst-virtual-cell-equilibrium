#!/usr/bin/env python
"""Pre-registered supplementary experiments for the equilibrium manuscript.

Experiment A is an anchor-free 2x2 factorial separating mean-field from
neighbourhood-mediated coupling. The decision rules are locked in
PREREGISTRATION_SUPPLEMENTARY_EXPERIMENTS.md and are restated, in the same
words, in the generated report.
"""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import sparse

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE
sys.path.insert(0, str(HERE))

from run_experiments import DISPLAY_NAMES, benchmark_dataset, load_config, state_from_config  # noqa: E402
from run_statistical_analysis import paired_summary  # noqa: E402
from src.equilibrium_engine import (  # noqa: E402
    EmpiricalSpatialEquilibriumModel,
    jensen_shannon_distance,
    strategy_fractions,
)


PERTURBATION_SEEDS = [7, 17, 29, 43, 61]
COUPLING_MODES = {"neighbourhood": "spatial", "mean-field": "no_spatial"}
ANCHOR_FACTOR = "anchor"
COUPLING_FACTOR = "coupling"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--config", default=str(HERE / "config" / "datasets.json"))
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    parser.add_argument("--experiment", choices=["A", "B", "C"], default="A")
    parser.add_argument("--run-index", type=int, default=1, help="Second process for the sign-agreement control")
    parser.add_argument("--compare-repeats", choices=["A", "B", "C"], default=None, help="Compare run 1 and run 2 instead of simulating")
    return parser.parse_args()


def numeric_environment() -> dict[str, str]:
    stamp = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        stamp["blas_threads"] = "threadpoolctl not installed"
    else:
        pools = threadpool_info()
        stamp["blas_threads"] = ";".join(
            f"{pool.get('internal_api', 'unknown')}={pool.get('num_threads', '?')}" for pool in pools
        ) or "no pooled BLAS reported"
    return stamp


def build_model(state, memory_weight: float, config: dict) -> EmpiricalSpatialEquilibriumModel:
    return EmpiricalSpatialEquilibriumModel(
        state,
        k=int(config["default_k"]),
        memory_weight=float(memory_weight),
        interaction_weight=float(config["interaction_weight"]),
        laplace=0.5,
    )


def mean_field_term_spread(model: EmpiricalSpatialEquilibriumModel, labels: np.ndarray) -> float:
    fractions = strategy_fractions(labels, model.n_strategies)
    term = model.interaction_weight * (fractions @ model.interaction_matrix.T)
    return float(np.ptp(term))


def experiment_a(states: list, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    default_anchor = float(config["memory_weight"])
    anchors = {"0": 0.0, "default": default_anchor}
    published = None
    table_dir = Path(HERE / "outputs" / "tables")
    if (table_dir / "benchmark_equilibrium_recovery.csv").exists():
        published = pd.read_csv(table_dir / "benchmark_equilibrium_recovery.csv")

    rows: list[dict] = []
    diagnostics: list[dict] = []
    cell_values: dict[tuple, float] = {}
    for state in states:
        reference_model = build_model(state, default_anchor, config)
        control = reference_model.simulate(max_rounds=int(config["max_rounds"]))
        control_fractions = control.fractions
        floor = 1.0 - round(len(control.labels) * float(config["stability_fraction"])) / len(control.labels)

        stored_spatial = None
        if published is not None:
            match = published[
                (published["dataset"] == state.name)
                & (published["benchmark"] == "spatial_recovery")
                & (published["seed"].isin(PERTURBATION_SEEDS))
            ]
            if len(match) == len(PERTURBATION_SEEDS):
                stored_spatial = float(match["exact_recovery_to_control"].mean())

        for anchor_label, anchor_value in anchors.items():
            model = build_model(state, anchor_value, config)
            if not np.array_equal(model.interaction_matrix, reference_model.interaction_matrix):
                raise AssertionError(f"{state.name}: interaction matrix changed with the anchor weight")
            for coupling, mode in COUPLING_MODES.items():
                for seed in PERTURBATION_SEEDS:
                    perturbed = reference_model.perturb_labels(control.labels, float(config["stability_fraction"]), seed)
                    result = model.simulate(initial_labels=perturbed, max_rounds=int(config["max_rounds"]), mode=mode)
                    recovery = float(np.mean(result.labels == control.labels))
                    cell_values[(state.name, anchor_value, coupling, seed)] = recovery
                    rows.append(
                        {
                            "unit": state.name,
                            "source_group": state.source_group,
                            "n_spots": int(len(control.labels)),
                            "n_strategies": int(reference_model.n_strategies),
                            ANCHOR_FACTOR: anchor_value,
                            ANCHOR_FACTOR + "_label": anchor_label,
                            COUPLING_FACTOR: coupling,
                            "engine_mode": mode,
                            "seed": seed,
                            "perturbation_fraction": float(config["stability_fraction"]),
                            "unperturbed_floor": floor,
                            "below_floor": bool(recovery < floor - 1e-15),
                            "exact_recovery_to_control": recovery,
                            "terminal_labels_equal_perturbed": bool(np.array_equal(result.labels, perturbed)),
                            "labels_restored": int(np.sum((result.labels == control.labels) & (perturbed != control.labels))),
                            "labels_displaced": int(np.sum((result.labels != control.labels) & (perturbed == control.labels))),
                            "jsd_to_control_equilibrium": jensen_shannon_distance(result.fractions, control_fractions),
                            "assignment_accuracy_to_observed_realst_terminal": float(
                                np.mean(result.labels == state.observed_final_labels)
                            ),
                            "rounds": int(result.rounds),
                            "converged": bool(result.converged),
                            "terminal_change_fraction": float(result.terminal_change_fraction),
                            "terminal_distinct_strategies": int(len(np.unique(result.labels))),
                            "terminal_dominant_fraction": float(np.max(strategy_fractions(result.labels, reference_model.n_strategies))),
                            "meanfield_term_spread_at_control": mean_field_term_spread(model, control.labels),
                        }
                    )
        pipeline = [
            row["exact_recovery_to_control"]
            for row in benchmark_dataset(state, config)[0]
            if row["benchmark"] == "spatial_recovery" and row["seed"] in PERTURBATION_SEEDS
        ]
        mine = [cell_values[(state.name, default_anchor, "neighbourhood", seed)] for seed in PERTURBATION_SEEDS]
        if len(pipeline) != len(PERTURBATION_SEEDS):
            raise AssertionError(f"{state.name}: expected {len(PERTURBATION_SEEDS)} spatial recovery runs")
        if max(abs(a - b) for a, b in zip(mine, pipeline)) > 1e-15:
            raise AssertionError(
                f"{state.name}: the anchor-default neighbourhood arm does not reproduce the manuscript pipeline"
            )
        stored_delta = abs(float(np.mean(mine)) - stored_spatial) if stored_spatial is not None else float("nan")

        observed = strategy_fractions(state.observed_final_labels, reference_model.n_strategies)
        diagnostics.append(
            {
                "unit": state.name,
                "n_spots": int(len(control.labels)),
                "n_strategies": int(reference_model.n_strategies),
                "control_strategies_at_equilibrium": int(len(np.unique(control.labels))),
                "unperturbed_floor": floor,
                "reference_jsd_to_observed": jensen_shannon_distance(control_fractions, observed),
                "meanfield_term_spread_at_control": mean_field_term_spread(reference_model, control.labels),
                "spatial_recovery_this_process": float(np.mean(mine)),
                "spatial_recovery_stored_table": stored_spatial,
                "stored_table_delta": stored_delta,
                "meanfield_term_spread_at_perturbed": float(
                    np.mean(
                        [
                            mean_field_term_spread(
                                reference_model,
                                reference_model.perturb_labels(control.labels, float(config["stability_fraction"]), seed),
                            )
                            for seed in PERTURBATION_SEEDS
                        ]
                    )
                ),
                "anchor_default": default_anchor,
                "anchor_exceeds_meanfield_spread": bool(default_anchor > mean_field_term_spread(reference_model, control.labels)),
            }
        )

    runs = pd.DataFrame(rows)
    run_diagnostics = pd.DataFrame(diagnostics)
    contrasts = a_contrasts(runs, float(default_anchor))
    return runs, contrasts, run_diagnostics


def cell_means(runs: pd.DataFrame, metrics: str) -> pd.DataFrame:
    frame = runs.groupby(["unit", ANCHOR_FACTOR, COUPLING_FACTOR], as_index=False)[metrics].mean()
    return frame.pivot_table(index="unit", columns=[ANCHOR_FACTOR, COUPLING_FACTOR], values=metrics)


def unit_order(runs: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(runs["unit"]))


def a_contrasts(runs: pd.DataFrame, default_anchor: float) -> pd.DataFrame:
    recovery = cell_means(runs, "exact_recovery_to_control")
    jsd = cell_means(runs, "jsd_to_control_equilibrium")
    units = unit_order(runs)

    def pair(frame: pd.DataFrame, anchor: float, left: str, right: str) -> np.ndarray:
        return np.array([frame.loc[unit, (anchor, left)] - frame.loc[unit, (anchor, right)] for unit in units], dtype=float)

    def across(frame: pd.DataFrame, coupling: str, top: float, bottom: float) -> np.ndarray:
        return np.array([frame.loc[unit, (top, coupling)] - frame.loc[unit, (bottom, coupling)] for unit in units], dtype=float)

    definitions = [
        (
            "primary",
            "A1_neighbourhood_minus_meanfield_anchor0_recovery",
            "recovery",
            pair(recovery, 0.0, "neighbourhood", "mean-field"),
            "Pre-registered primary contrast of Experiment A.",
        ),
        (
            "secondary",
            "A2_anchor_effect_under_neighbourhood_recovery",
            "recovery",
            -across(recovery, "neighbourhood", default_anchor, 0.0),
            "Anchor 0 minus anchor default under neighbourhood coupling.",
        ),
        (
            "secondary",
            "A3_anchor_effect_under_meanfield_recovery",
            "recovery",
            -across(recovery, "mean-field", default_anchor, 0.0),
            "Anchor 0 minus anchor default under mean-field coupling.",
        ),
        (
            "secondary",
            "A4_factorial_interaction_recovery",
            "recovery",
            pair(recovery, 0.0, "neighbourhood", "mean-field") - pair(recovery, default_anchor, "neighbourhood", "mean-field"),
            "2x2 interaction: coupling contrast at anchor 0 minus the same contrast at the default anchor.",
        ),
        (
            "secondary",
            "A5_neighbourhood_minus_meanfield_anchor0_jsd",
            "jsd_to_control_equilibrium",
            -pair(jsd, 0.0, "neighbourhood", "mean-field"),
            "Composition distance version of the primary contrast; positive favours neighbourhood.",
        ),
    ]

    rows: list[dict] = []
    for role, name, metric, values, note in definitions:
        summary = paired_summary(values)
        floor = runs.groupby("unit")["unperturbed_floor"].first().reindex(units).to_numpy()
        neigh0 = np.array([recovery.loc[unit, (0.0, "neighbourhood")] for unit in units], dtype=float)
        row = {
            "experiment": "A",
            "role": role,
            "contrast": name,
            "metric": metric,
            "unit_definition": "dataset-run (6 pre-registered units; 5 independent sections)",
            "sign_positive_units": int(np.sum(values > 0)),
            "sign_negative_units": int(np.sum(values < 0)),
            "sign_zero_units": int(np.sum(values == 0)),
            "per_unit_values": ";".join(f"{unit}={value:.6f}" for unit, value in zip(units, values)),
            "anchor0_neighbourhood_below_floor_units": int(np.sum(neigh0 < floor - 1e-15)),
            "note": note,
            **summary,
        }
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["holm_adjusted_p_value"] = holm_adjust(frame, "secondary", None)

    # The manuscript's Table 2 convention pairs the 30 (dataset, seed) runs.
    # Reported as a descriptive sensitivity analysis, not as an independent-n claim.
    per_seed = runs.pivot_table(index=["unit", "seed"], columns=[ANCHOR_FACTOR, COUPLING_FACTOR], values="exact_recovery_to_control")
    wide = per_seed.reset_index()
    neigh = np.array([row[(0.0, "neighbourhood")] for _, row in wide.iterrows()], dtype=float)
    field = np.array([row[(0.0, "mean-field")] for _, row in wide.iterrows()], dtype=float)
    seed_level = paired_summary(neigh - field)
    for key, value in seed_level.items():
        frame[f"manuscript_convention_30run_{key}"] = [value] + [np.nan] * (len(frame) - 1)
    return frame


def holm_cell(value) -> str:
    return "not corrected" if pd.isna(value) else f"{value:.4g}"


def estimate_interactions_masked(labels, neighbors, n_strategies, laplace, held_out):
    neighbor_labels = labels[neighbors]
    counts = np.full((n_strategies, n_strategies), float(laplace), dtype=float)
    for source in range(n_strategies):
        if source == held_out:
            continue
        source_neighbors = neighbor_labels[labels == source]
        if source_neighbors.size:
            counts[source] += np.bincount(source_neighbors.ravel(), minlength=n_strategies)
    conditional = counts / counts.sum(axis=1, keepdims=True)
    global_frequency = strategy_fractions(labels, n_strategies)
    expected = np.maximum(global_frequency[None, :], 1e-8)
    enrichment = np.log((conditional + 1e-8) / expected)
    enrichment -= enrichment.mean(axis=1, keepdims=True)
    return np.clip(enrichment, -2.5, 2.5).astype(np.float32)


def perturbed_subset(labels, strategy_index, fraction, seed, n_strategies):
    rng = np.random.default_rng(seed)
    candidates = np.flatnonzero(labels == strategy_index)
    perturbed = np.asarray(labels, dtype=np.int16).copy()
    if candidates.size == 0:
        return perturbed, candidates
    n_change = max(1, int(round(candidates.size * fraction)))
    chosen = rng.choice(candidates, size=min(n_change, candidates.size), replace=False)
    offsets = rng.integers(1, n_strategies, size=chosen.size)
    perturbed[chosen] = (perturbed[chosen] + offsets) % n_strategies
    return perturbed, chosen


def experiment_b(states: list, config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    default_anchor = float(config["memory_weight"])
    fraction = float(config["stability_fraction"])
    max_rounds = int(config["max_rounds"])
    anchors = {"default": default_anchor, "zero": 0.0}

    prepared = {}
    for state in states:
        base = build_model(state, default_anchor, config)
        control = base.simulate(max_rounds=max_rounds)
        n = len(control.labels)
        modal = int(np.argmax(strategy_fractions(control.labels, base.n_strategies)))
        prepared[state.name] = {
            "state": state,
            "base": base,
            "models": {label: build_model(state, value, config) for label, value in anchors.items()},
            "control": control,
            "floor": 1.0 - round(n * fraction) / n,
            "constant_predictor": float(np.mean(control.labels == modal)),
            "n_strategies": int(base.n_strategies),
        }

    for name, item in prepared.items():
        unmasked = estimate_interactions_masked(
            item["state"].initial_labels, item["base"].neighbors, item["n_strategies"], 0.5, None
        )
        if not np.array_equal(unmasked, item["base"].interaction_matrix):
            raise AssertionError(f"{name}: masked estimator does not reproduce the engine estimator with nothing held out")

    transfer_rows: list[dict] = []
    for target_name, target in prepared.items():
        for source_name, source in prepared.items():
            w = source["base"].interaction_matrix
            for anchor_label, anchor_value in anchors.items():
                model = target["models"][anchor_label]
                for seed in PERTURBATION_SEEDS:
                    perturbed = target["base"].perturb_labels(target["control"].labels, fraction, seed)
                    model.interaction_matrix = w.copy()
                    result = model.simulate(initial_labels=perturbed, max_rounds=max_rounds, mode="spatial")
                    recovery = float(np.mean(result.labels == target["control"].labels))
                    transfer_rows.append(
                        {
                            "family": "transfer",
                            "unit": target_name,
                            "w_source": source_name,
                            "w_origin": "self" if source_name == target_name else "transferred",
                            ANCHOR_FACTOR: anchor_value,
                            "anchor_label": anchor_label,
                            "seed": seed,
                            "n_spots": int(len(target["control"].labels)),
                            "perturbation_fraction": fraction,
                            "unperturbed_floor": target["floor"],
                            "net_of_floor": recovery - target["floor"],
                            "exact_recovery_to_control": recovery,
                            "constant_predictor_recovery": target["constant_predictor"],
                            "jsd_to_control_equilibrium": jensen_shannon_distance(
                                result.fractions, target["control"].fractions
                            ),
                            "terminal_distinct_strategies": int(len(np.unique(result.labels))),
                        }
                    )

    lomo_rows: list[dict] = []
    for target_name, target in prepared.items():
        state, base = target["state"], target["base"]
        for strategy_index, strategy in enumerate(state.strategies):
            w_lomo = estimate_interactions_masked(
                state.initial_labels, base.neighbors, target["n_strategies"], 0.5, strategy_index
            )
            for anchor_label, anchor_value in anchors.items():
                model = target["models"][anchor_label]
                for seed in PERTURBATION_SEEDS:
                    perturbed, chosen = perturbed_subset(
                        target["control"].labels, strategy_index, fraction, seed, target["n_strategies"]
                    )
                    if chosen.size == 0:
                        continue
                    record: dict[str, dict[str, float]] = {}
                    for origin, w in (("self", base.interaction_matrix), ("held_out_row", w_lomo)):
                        model.interaction_matrix = w.copy()
                        result = model.simulate(initial_labels=perturbed, max_rounds=max_rounds, mode="spatial")
                        record[origin] = {
                            "restoration": float(np.mean(result.labels[chosen] == target["control"].labels[chosen])),
                            "jsd": jensen_shannon_distance(result.fractions, target["control"].fractions),
                            "dominant": float(np.max(strategy_fractions(result.labels, target["n_strategies"]))),
                        }
                    for origin, values in record.items():
                        lomo_rows.append(
                            {
                                "family": "leave_one_strategy_out",
                                "unit": target_name,
                                "held_out_strategy": strategy,
                                "w_origin": origin,
                                ANCHOR_FACTOR: anchor_value,
                                "anchor_label": anchor_label,
                                "seed": seed,
                                "n_perturbed_spots": int(chosen.size),
                                "n_spots": int(len(target["control"].labels)),
                                "perturbation_fraction": fraction,
                                "restoration_of_held_out_spots": values["restoration"],
                                "random_choice_baseline": 1.0 / (target["n_strategies"] - 1),
                                "jsd_to_control_equilibrium": values["jsd"],
                                "terminal_dominant_fraction": values["dominant"],
                            }
                        )

    transfer = pd.DataFrame(transfer_rows)
    lomo = pd.DataFrame(lomo_rows)
    contrasts = b_contrasts(transfer, lomo, default_anchor)
    return transfer, lomo, contrasts


def b_contrasts(transfer: pd.DataFrame, lomo: pd.DataFrame, default_anchor: float) -> pd.DataFrame:
    units = list(dict.fromkeys(transfer["unit"]))

    def per_unit(frame: pd.DataFrame, column: str, mask) -> np.ndarray:
        return frame[mask].groupby("unit")[column].mean().reindex(units).to_numpy(dtype=float)

    anchor_default = transfer[ANCHOR_FACTOR] == default_anchor
    anchor_zero = transfer[ANCHOR_FACTOR] == 0.0
    transferred = transfer["w_origin"] == "transferred"

    transfer_net = per_unit(transfer, "net_of_floor", anchor_default & transferred)
    transfer_raw = per_unit(transfer, "exact_recovery_to_control", anchor_default & transferred)
    self_raw = per_unit(transfer, "exact_recovery_to_control", anchor_default & ~transferred)
    zero_net = per_unit(transfer, "net_of_floor", anchor_zero & transferred)
    margin = per_unit(transfer, "constant_predictor_recovery", anchor_default & transferred)
    floor = per_unit(transfer, "unperturbed_floor", anchor_default & transferred)

    lomo_anchor = lomo[ANCHOR_FACTOR] == 0.0
    held = per_unit(lomo, "restoration_of_held_out_spots", lomo_anchor & (lomo["w_origin"] == "held_out_row"))
    self_lomo = per_unit(lomo, "restoration_of_held_out_spots", lomo_anchor & (lomo["w_origin"] == "self"))
    baseline = per_unit(lomo, "random_choice_baseline", lomo_anchor & (lomo["w_origin"] == "held_out_row"))

    definitions = [
        ("transfer", "primary", "B1_transfer_recovery_minus_floor", "recovery", transfer_net,
         "Pre-registered primary of Experiment B: net restoration under a transferred interaction matrix."),
        ("transfer", "secondary", "B2_transfer_minus_self_recovery", "recovery", transfer_raw - self_raw,
         "Generalisation gap: transferred minus the same run with its own estimated matrix."),
        ("transfer", "secondary", "B3_transfer_net_of_floor_anchor0", "recovery", zero_net,
         "Same net restoration with the memory anchor removed."),
        ("transfer", "secondary", "B4_transfer_minus_constant_predictor", "recovery", transfer_raw - margin,
         "Margin over predicting the modal strategy everywhere."),
        ("transfer", "secondary", "B5_transfer_minus_floor_jsd", "jsd_to_control_equilibrium",
         -per_unit(transfer, "jsd_to_control_equilibrium", anchor_default & transferred)
         + per_unit(transfer, "jsd_to_control_equilibrium", anchor_default & ~transferred),
         "Composition distance of transferred runs relative to self runs; positive favours transfer."),
        ("leave_one_strategy_out", "secondary", "B6_self_minus_held_out_row_restoration", "restoration",
         self_lomo - held,
         "How much of the held-out strategy restoration depends on its own interaction row."),
        ("leave_one_strategy_out", "secondary", "B7_held_out_row_minus_random_baseline", "restoration",
         held - baseline,
         "Whether restoration survives without the held-out strategy's interaction row at all."),
    ]

    rows: list[dict] = []
    for family, role, name, metric, values, note in definitions:
        rows.append(
            {
                "experiment": "B",
                "family": family,
                "role": role,
                "contrast": name,
                "metric": metric,
                "unit_definition": "target section (6 pre-registered units; 5 independent sections)",
                "sign_positive_units": int(np.sum(values > 0)),
                "sign_negative_units": int(np.sum(values < 0)),
                "sign_zero_units": int(np.sum(values == 0)),
                "per_unit_values": ";".join(f"{unit}={value:.6f}" for unit, value in zip(units, values)),
                "floor_mean": float(np.mean(floor)),
                "note": note,
                **paired_summary(values),
            }
        )
    frame = pd.DataFrame(rows)
    frame["holm_adjusted_p_value"] = holm_adjust(frame, "secondary", "family")
    return frame


BASELINE_IDS = ["majority_knn", "weighted_knn", "mean_field", "label_prop", "mrf_icm"]
ARM_INFORMATION = {
    "perturbed_input": "the corrupted labelling, copied through unchanged (the no-method floor)",
    "mean_field": "marginal of the corrupted labelling only; no spatial term",
    "majority_knn": "corrupted labels and the k-nearest-neighbour graph",
    "weighted_knn": "corrupted labels, graph and neighbour distances",
    "label_prop": "corrupted labels and graph, smoothed without clamping so no spot is flagged as corrupted",
    "mrf_icm": "corrupted labels, graph and the same interaction matrix the game was fitted with",
    "mrf_synchronous": "diagnostic only: the same MRF energy updated synchronously rather than site by site",
    "game_anchor_default": "corrupted labels, graph, the reference-fitted interaction matrix and the memory anchor",
    "game_anchor_zero": "as the game at the manuscript anchor, with the memory anchor removed",
}


def argmax_keep_current(utility: np.ndarray, current: np.ndarray) -> np.ndarray:
    out = utility.copy()
    out[np.arange(len(current)), current] += 1e-7
    return out.argmax(axis=1).astype(np.int16)


def neighbour_votes(labels: np.ndarray, neighbors: np.ndarray, n_strategies: int, weights: np.ndarray | None = None) -> np.ndarray:
    onehot = np.zeros((len(labels), n_strategies), dtype=np.float64)
    onehot[np.arange(len(labels)), labels] = 1.0
    gathered = onehot[neighbors]
    if weights is not None:
        gathered = gathered * weights[:, :, None]
    return gathered.sum(axis=1)


def inverse_distance_weights(coordinates: np.ndarray, neighbors: np.ndarray) -> np.ndarray:
    delta = coordinates[neighbors] - coordinates[:, None, :]
    distances = np.linalg.norm(delta, axis=2)
    positive = distances[distances > 0]
    floor = float(np.median(positive)) * 0.01 if positive.size else 1e-9
    return 1.0 / np.maximum(distances, floor)


def label_propagation(labels: np.ndarray, neighbors: np.ndarray, n_strategies: int, alpha: float = 0.9, sweeps: int = 200) -> np.ndarray:
    """Graph-smoothing denoiser over noisy labels; no node is clamped, so no arm is told which labels are corrupted."""
    n = len(labels)
    rows = np.repeat(np.arange(n), neighbors.shape[1])
    adjacency = sparse.csr_matrix(
        (np.ones(rows.size), (rows, neighbors.ravel())), shape=(n, n), dtype=np.float64
    )
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    degree[degree == 0.0] = 1.0
    step = sparse.diags(1.0 / degree) @ adjacency

    evidence = np.zeros((n, n_strategies), dtype=np.float64)
    evidence[np.arange(n), labels] = 1.0
    signal = evidence.copy()
    for _ in range(sweeps):
        previous = signal.copy()
        signal = np.asarray(alpha * (step @ signal)) + (1.0 - alpha) * evidence
        if np.max(np.abs(signal - previous)) < 1e-9:
            break
    return signal.argmax(axis=1).astype(np.int16)


def mrf_synchronous_best_response(
    labels: np.ndarray, neighbors: np.ndarray, interaction: np.ndarray, interaction_weight: float,
    n_strategies: int, max_rounds: int
) -> np.ndarray:
    """Same arithmetic path as the engine, minus the anchor: kept to test whether the two are one and the same."""
    current = np.asarray(labels, dtype=np.int16).copy()
    interaction = np.asarray(interaction, dtype=np.float32)
    for _ in range(int(max_rounds)):
        fractions = neighbour_votes(current, neighbors, n_strategies).astype(np.float32) / np.float32(neighbors.shape[1])
        utility = (interaction_weight * (fractions @ interaction.T)).astype(np.float32)
        updated = argmax_keep_current(utility, current)
        if np.array_equal(updated, current):
            break
        current = updated
    return current


def mrf_icm(
    labels: np.ndarray, neighbors: np.ndarray, interaction: np.ndarray, interaction_weight: float,
    n_strategies: int, sweeps: int, seed: int
) -> np.ndarray:
    """Textbook sequential single-site ICM on the same multinomial MRF energy."""
    current = np.asarray(labels, dtype=np.int16).copy()
    n = len(current)
    onehot = np.zeros((n, n_strategies), dtype=np.float64)
    onehot[np.arange(n), current] = 1.0
    counts = onehot[neighbors].sum(axis=1)
    weights = np.asarray(interaction, dtype=np.float64).T * float(interaction_weight)
    rng = np.random.default_rng(seed)
    for _ in range(int(sweeps)):
        changed = 0
        for node in rng.permutation(n):
            utility = counts[node] @ weights
            utility[current[node]] += 1e-7
            best = int(utility.argmax())
            if best == current[node]:
                continue
            neighbours_of_node = neighbors[node]
            counts[neighbours_of_node, current[node]] -= 1.0
            counts[neighbours_of_node, best] += 1.0
            current[node] = np.int16(best)
            changed += 1
        if changed == 0:
            break
    return current


def experiment_c(states: list, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    default_anchor = float(config["memory_weight"])
    fraction = float(config["stability_fraction"])
    max_rounds = int(config["max_rounds"])
    interaction_weight = float(config["interaction_weight"])
    game_arms = {"game_anchor_default": default_anchor, "game_anchor_zero": 0.0}

    rows: list[dict] = []
    for state in states:
        reference_model = build_model(state, default_anchor, config)
        control = reference_model.simulate(max_rounds=max_rounds)
        neighbors = reference_model.neighbors
        interaction = reference_model.interaction_matrix
        n_strategies = reference_model.n_strategies
        coordinates = state.coordinates

        for seed in PERTURBATION_SEEDS:
            origins = (("model_equilibrium", control.labels), ("observed_reference", state.observed_final_labels))
            for origin, base_labels in origins:
                perturbed = reference_model.perturb_labels(base_labels, fraction, seed)
                corrupted = perturbed != base_labels
                input_marginal = strategy_fractions(perturbed, n_strategies)
                base_marginal = strategy_fractions(base_labels, n_strategies)
                arms = {
                    "perturbed_input": perturbed,
                    "mean_field": np.full(len(base_labels), int(input_marginal.argmax()), dtype=np.int16),
                }
                votes = neighbour_votes(perturbed, neighbors, n_strategies)
                arms["majority_knn"] = argmax_keep_current(votes, perturbed)
                weighted = neighbour_votes(perturbed, neighbors, n_strategies, inverse_distance_weights(coordinates, neighbors))
                arms["weighted_knn"] = argmax_keep_current(weighted, perturbed)
                arms["label_prop"] = label_propagation(perturbed, neighbors, n_strategies)
                arms["mrf_icm"] = mrf_icm(perturbed, neighbors, interaction, interaction_weight, n_strategies, 10, seed)
                arms["mrf_synchronous"] = mrf_synchronous_best_response(
                    perturbed, neighbors, interaction, interaction_weight, n_strategies, max_rounds
                )
                for arm, anchor_value in game_arms.items():
                    model = build_model(state, anchor_value, config)
                    arms[arm] = model.simulate(initial_labels=perturbed, max_rounds=max_rounds, mode="spatial").labels
                identical_to_anchor_free_game = bool(
                    np.array_equal(arms["mrf_synchronous"], arms["game_anchor_zero"])
                )

                for arm, predicted in arms.items():
                    rows.append(
                        {
                            "unit": state.name,
                            "arm": arm,
                            "arm_class": "game" if arm.startswith("game") else "reference_or_baseline",
                            "inputs_used": ARM_INFORMATION[arm],
                            "mrf_synchronous_equals_anchor_free_game": int(identical_to_anchor_free_game),
                            "input_origin": origin,
                            "seed": seed,
                            "n_spots": int(len(base_labels)),
                            "perturbation_fraction": fraction,
                            "exact_recovery_to_reference_state": float(np.mean(predicted == base_labels)),
                            "exact_recovery_to_control": float(np.mean(predicted == control.labels)),
                            "accuracy_to_observed_reference_labels": float(np.mean(predicted == state.observed_final_labels)),
                            "restoration_of_corrupted_spots": float(
                                np.mean(predicted[corrupted] == base_labels[corrupted])
                            ),
                            "mean_field_marginal_matches_base": (
                                int(input_marginal.argmax()) == int(base_marginal.argmax())
                                if arm == "mean_field"
                                else np.nan
                            ),
                            "k": int(config["default_k"]),
                            "interaction_weight": interaction_weight,
                            "anchor": game_arms.get(arm, np.nan),
                            "max_rounds": max_rounds,
                        }
                    )

    frame = pd.DataFrame(rows)
    return frame, c_contrasts(frame)


def c_contrasts(runs: pd.DataFrame) -> pd.DataFrame:
    units = list(dict.fromkeys(runs["unit"]))

    def pivot_for(origin: str) -> pd.DataFrame:
        subset = runs[runs["input_origin"] == origin]
        means = subset.groupby(["unit", "arm"], as_index=False)["exact_recovery_to_reference_state"].mean()
        return means.pivot(index="unit", columns="arm", values="exact_recovery_to_reference_state").reindex(units)

    equilibrium = pivot_for("model_equilibrium")
    observed = pivot_for("observed_reference")

    def game_minus_best(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        best = frame[BASELINE_IDS].max(axis=1).to_numpy(dtype=float)
        return frame["game_anchor_default"].to_numpy(dtype=float) - best, frame[BASELINE_IDS].idxmax(axis=1).tolist()

    primary_values, primary_best = game_minus_best(equilibrium)
    fair_values, fair_best = game_minus_best(observed)

    def subset_for(frame: pd.DataFrame) -> pd.DataFrame:
        subset = runs[runs["input_origin"] == frame]
        means = subset.groupby(["unit", "arm"], as_index=False)["restoration_of_corrupted_spots"].mean()
        return means.pivot(index="unit", columns="arm", values="restoration_of_corrupted_spots").reindex(units)

    equilibrium_subset = subset_for("model_equilibrium")
    observed_subset = subset_for("observed_reference")
    best_subset_equilibrium = equilibrium_subset[BASELINE_IDS].max(axis=1).to_numpy(dtype=float)
    best_subset_observed = observed_subset[BASELINE_IDS].max(axis=1).to_numpy(dtype=float)

    definitions = [
        ("model_equilibrium", "primary", "C1_game_minus_best_baseline", primary_values,
         "Pre-registered primary of Experiment C: the game against the strongest reimplemented baseline on each unit, "
         "scored as exact recovery of the model's own unperturbed equilibrium.",
         ";".join(f"{unit}:{name}" for unit, name in zip(units, primary_best))),
        ("model_equilibrium", "secondary", "C2_game_minus_mrf_icm",
         equilibrium["game_anchor_default"].to_numpy(dtype=float) - equilibrium["mrf_icm"].to_numpy(dtype=float),
         "Parity check with the baseline that shares the game's interaction matrix.", ""),
        ("model_equilibrium", "secondary", "C3_game_minus_majority_knn",
         equilibrium["game_anchor_default"].to_numpy(dtype=float) - equilibrium["majority_knn"].to_numpy(dtype=float),
         "Parity check with the simplest neighbour-vote baseline.", ""),
        ("model_equilibrium", "secondary", "C4_anchor0_game_minus_best_baseline",
         equilibrium["game_anchor_zero"].to_numpy(dtype=float) - equilibrium[BASELINE_IDS].max(axis=1).to_numpy(dtype=float),
         "The game without its memory anchor against the same baselines.", ""),
        ("observed_reference", "secondary", "C5_game_minus_best_baseline_fair_race", fair_values,
         "The same comparison when the corrupted input is the observed Real-ST labelling rather than the game's own "
         "fixed point, which removes the self-derived-target advantage.",
         ";".join(f"{unit}:{name}" for unit, name in zip(units, fair_best))),
        ("observed_reference", "secondary", "C6_game_minus_mrf_icm_fair_race",
         observed["game_anchor_default"].to_numpy(dtype=float) - observed["mrf_icm"].to_numpy(dtype=float),
         "Interaction-matrix parity check on the fair-race input.", ""),
        ("model_equilibrium", "post_hoc", "C7_game_minus_best_baseline_corrupted_subset",
         equilibrium_subset["game_anchor_default"].to_numpy(dtype=float) - best_subset_equilibrium,
         "Added after the primary result was known. The overall metric gives every arm credit for the 95% of spots it "
         "was handed; this column scores only the 5% the task is about.", ""),
        ("observed_reference", "post_hoc", "C8_game_minus_best_baseline_corrupted_subset_fair_race",
         observed_subset["game_anchor_default"].to_numpy(dtype=float) - best_subset_observed,
         "Same post-hoc subset metric on the fair-race input.", ""),
        ("model_equilibrium", "post_hoc", "C9_game_minus_copying_the_input",
         equilibrium["game_anchor_default"].to_numpy(dtype=float) - equilibrium["perturbed_input"].to_numpy(dtype=float),
         "The game against the no-method option of returning the corrupted input unchanged, on the manuscript metric.", ""),
        ("observed_reference", "post_hoc", "C10_game_minus_copying_the_input_fair_race",
         observed["game_anchor_default"].to_numpy(dtype=float) - observed["perturbed_input"].to_numpy(dtype=float),
         "The same no-method comparison when the target is the observed Real-ST labelling.", ""),
    ]

    rows: list[dict] = []
    for reference_state, role, name, values, note, best_name in definitions:
        rows.append(
            {
                "experiment": "C",
                "reference_state": reference_state,
                "role": role,
                "contrast": name,
                "metric": "restoration_of_corrupted_spots" if "corrupted_subset" in name else "exact_recovery_to_reference_state",
                "unit_definition": "dataset-run (6 pre-registered units; 5 independent sections)",
                "sign_positive_units": int(np.sum(values > 0)),
                "sign_negative_units": int(np.sum(values < 0)),
                "sign_zero_units": int(np.sum(values == 0)),
                "per_unit_values": ";".join(f"{unit}={value:.6f}" for unit, value in zip(units, values)),
                "best_baseline_per_unit": best_name,
                "note": note,
                **paired_summary(values),
            }
        )

    frame = pd.DataFrame(rows)
    adjusted = np.full(len(frame), np.nan)
    for role in ("secondary", "post_hoc"):
        values = holm_adjust(frame, role, "reference_state")
        filled = ~np.isnan(values)
        adjusted[filled] = values[filled]
    frame["holm_adjusted_p_value"] = adjusted
    return frame


def compare_repeats(table_dir: Path, experiment: str) -> int:
    prefix = f"supplementary_experiment_{experiment}_"
    canonical = sorted(p for p in table_dir.glob(prefix + "*.csv") if ".run" not in p.name and "environment" not in p.name)
    if not canonical:
        raise AssertionError(f"no {experiment} tables found in {table_dir}")
    worst = 0.0
    total = 0
    for path in canonical:
        repeat = path.with_name(path.stem + ".run2.csv")
        if not repeat.exists():
            raise AssertionError(f"missing second-process repeat for {path.name}")
        left, right = pd.read_csv(path), pd.read_csv(repeat)
        if left.shape != right.shape:
            raise AssertionError(f"{path.name}: repeats differ in shape {left.shape} vs {right.shape}")
        for column in left.columns:
            if not pd.api.types.is_numeric_dtype(left[column]) or not pd.api.types.is_numeric_dtype(right[column]):
                if not left[column].astype(str).equals(right[column].astype(str)):
                    raise AssertionError(f"{path.name}: non-numeric column {column} differs between repeats")
                continue
            gap = float(np.max(np.abs(left[column].to_numpy(dtype=float) - right[column].to_numpy(dtype=float))))
            worst = max(worst, gap)
            total += 1
    print(f"tables compared     : {len(canonical)}")
    print(f"numeric columns     : {total}")
    print(f"max absolute delta  : {worst:.3e}")
    ok = worst <= 1e-12
    print("REPEAT CONTROL: " + ("PASS" if ok else "FAIL - report affected arms as threshold-sensitive"))
    return 0 if ok else 1


def verdict(contrasts: pd.DataFrame, run_diagnostics: pd.DataFrame, runs: pd.DataFrame) -> list[str]:
    primary = contrasts[contrasts["contrast"] == "A1_neighbourhood_minus_meanfield_anchor0_recovery"].iloc[0]
    units = int(primary["n_pairs"])
    positive = int(primary["sign_positive_units"])
    anchor = float(contrasts[contrasts["contrast"] == "A2_anchor_effect_under_neighbourhood_recovery"].iloc[0]["mean_paired_difference"])

    field_cells = runs[(runs[ANCHOR_FACTOR] == 0.0) & (runs[COUPLING_FACTOR] == "mean-field")]
    collapsed = int((field_cells["terminal_distinct_strategies"] == 1).sum())
    total_field_cells = len(field_cells)

    recovery = cell_means(runs, "exact_recovery_to_control")
    units_used = unit_order(runs)
    floor = runs.groupby("unit")["unperturbed_floor"].first().reindex(units_used).to_numpy()
    neigh0 = np.array([recovery.loc[unit, (0.0, "neighbourhood")] for unit in units_used], dtype=float)
    below = int(np.sum(neigh0 < floor - 1e-15))

    lines = [
        f"- Primary contrast (neighbourhood - mean field at anchor 0) is positive in {positive} of {units} units; "
        f"mean difference {primary['mean_paired_difference']:.4f} "
        f"(bootstrap 95% CI {primary['bootstrap_ci_low']:.4f} to {primary['bootstrap_ci_high']:.4f}; "
        f"Wilcoxon P = {primary['wilcoxon_p_value']:.4g}, minimum attainable P at n = {units} is 0.03125).",
        f"- Structural caveat that must travel with that result: the mean-field arm at anchor 0 assigned every spot the "
        f"same utility vector and collapsed to a single strategy in {collapsed} of {total_field_cells} runs. "
        "A constant map cannot restore an individually perturbed label, so the direction of this contrast is partly "
        "structural; the informative content is its size and the anchor comparison below.",
        f"- Removing the anchor under neighbourhood coupling changed recovery by {anchor:.4f} per unit "
        f"(A2, Holm-adjusted P = {contrasts[contrasts['contrast'] == 'A2_anchor_effect_under_neighbourhood_recovery'].iloc[0]['holm_adjusted_p_value']:.4g}).",
        f"- The anchor-free neighbourhood arm fell below the unperturbed floor in {below} of {units} units, "
        "which bounds how much of the reported 0.962 is attributable to the memory anchor rather than to the "
        "neighbourhood-mediated update.",
    ]
    if positive == units:
        lines.append(
            "- Pre-registered decision rule: the prediction was met, so the spatial framing is not narrowed on the "
            "basis of the direction alone. The magnitude of A2 and the floor comparison decide how the dynamics "
            "claim is worded."
        )
    elif positive == 0:
        lines.append(
            "- Pre-registered decision rule: neighbourhood and mean field are indistinguishable or reversed at "
            "anchor 0, so the paper's spatial framing must be narrowed to an auditable counterfactual equilibrium "
            "layer and the mechanistic reading removed."
        )
    else:
        lines.append(
            f"- Pre-registered decision rule: sign consistency failed ({positive}/{units}), so the spatial framing "
            "is reported as supported only in the runs where it holds, not universally."
        )
    return lines


def degenerate_control_audit(runs: pd.DataFrame, default_anchor: float) -> list[str]:
    floor = runs.groupby("unit")["unperturbed_floor"].first()
    lines = [
        "At the manuscript's anchor, the mean-field arm is the update that the Methods section calls a no-dynamics "
        "control. Checking that claim run by run rather than one seed at a time:",
        "",
        "| Unit | Seeds where the update is the identity | Restored labels | Displaced labels | Recovery equals floor |",
        "| --- | --- | --- | --- | --- |",
    ]
    for unit in unit_order(runs):
        cell = runs[(runs["unit"] == unit) & (runs[ANCHOR_FACTOR] == default_anchor) & (runs[COUPLING_FACTOR] == "mean-field")]
        identity_seeds = int(cell["terminal_labels_equal_perturbed"].sum())
        restored = int(cell["labels_restored"].sum())
        displaced = int(cell["labels_displaced"].sum())
        at_floor = int(np.sum(np.abs(cell["exact_recovery_to_control"].to_numpy() - floor[unit]) < 1e-12))
        lines.append(f"| {unit} | {identity_seeds}/{len(cell)} | {restored} | {displaced} | {at_floor}/{len(cell)} |")
    return lines


def holm_adjust(rows: pd.DataFrame, role: str, family_column: str | None) -> np.ndarray:
    """Holm-adjust the given role within each declared family; primaries and other roles stay uncorrected."""
    adjusted = np.full(len(rows), np.nan)
    mask = (rows["role"] == role).to_numpy()
    families = rows[family_column].to_numpy() if family_column else np.full(len(rows), "_all_")
    for group in dict.fromkeys(families[mask]):
        positions = np.where(mask & (families == group))[0]
        pvals = rows.loc[positions, "wilcoxon_p_value"].to_numpy(dtype=float)
        order = np.argsort(pvals)
        running = 0.0
        step = np.empty(len(pvals))
        for rank, index in enumerate(order):
            step[index] = max(running, (len(pvals) - rank) * pvals[index])
            running = step[index]
        adjusted[positions] = np.minimum(step, 1.0)
    return adjusted


def write_report_a(path: Path, runs: pd.DataFrame, contrasts: pd.DataFrame, run_diagnostics: pd.DataFrame, env: dict) -> None:
    primary = contrasts[contrasts["contrast"] == "A1_neighbourhood_minus_meanfield_anchor0_recovery"].iloc[0]
    recovery = cell_means(runs, "exact_recovery_to_control")
    units = unit_order(runs)
    default_anchor = float(runs[runs[ANCHOR_FACTOR] > 0][ANCHOR_FACTOR].iloc[0])

    lines = [
        "# Experiment A - anchor-free 2x2 factorial",
        "",
        "Generated by `run_supplementary_experiments.py`; every number below is recomputed on each run.",
        "",
        "## Design as pre-registered",
        "",
        f"- Independent unit: one dataset-run ({len(units)} units). Spots and seeds are within-unit repeats.",
        f"- Fixed: k = 6, interaction weight = 0.5, Laplace = 0.5, max rounds = 40, perturbation fraction = 0.05.",
        f"- Perturbation seeds {PERTURBATION_SEEDS}, averaged to one value per unit before pairing.",
        f"- Anchor levels: 0.0 and {default_anchor} (the manuscript default). Coupling: neighbourhood vs mean field.",
        f"- Estimated interaction matrix verified identical across anchor levels for all {len(units)} units.",
        "",
        "## Cell means of exact recovery to the unperturbed equilibrium",
        "",
        "| Unit | Floor | Neighbourhood a=0 | Mean field a=0 | Neighbourhood a=default | Mean field a=default |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    floors = runs.groupby("unit")["unperturbed_floor"].first()
    for unit in units:
        lines.append(
            f"| {unit} | {floors[unit]:.4f} | {recovery.loc[unit, (0.0, 'neighbourhood')]:.4f} | "
            f"{recovery.loc[unit, (0.0, 'mean-field')]:.4f} | "
            f"{recovery.loc[unit, (default_anchor, 'neighbourhood')]:.4f} | "
            f"{recovery.loc[unit, (default_anchor, 'mean-field')]:.4f} |"
        )

    lines += [
        "",
        "## Contrasts",
        "",
        "| Role | Contrast | Mean diff | 95% CI | Sign pattern | Wilcoxon P | Holm P (secondaries only) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in contrasts.iterrows():
        lines.append(
            f"| {row['role']} | {row['contrast']} | {row['mean_paired_difference']:.4f} | "
            f"[{row['bootstrap_ci_low']:.4f}, {row['bootstrap_ci_high']:.4f}] | "
            f"+{row['sign_positive_units']}/-{row['sign_negative_units']}/{row['n_pairs']} | "
            f"{row['wilcoxon_p_value']:.4g} | {holm_cell(row['holm_adjusted_p_value'])} |"
        )

    seed_row = contrasts.iloc[0]
    lines += [
        "",
        "## Manuscript Table 2 convention (descriptive, not an independent-n claim)",
        "",
        f"Pairing the {int(seed_row['manuscript_convention_30run_n_pairs'])} (unit, seed) runs directly gives mean difference "
        f"{seed_row['manuscript_convention_30run_mean_paired_difference']:.4f} "
        f"(95% CI {seed_row['manuscript_convention_30run_bootstrap_ci_low']:.4f} to "
        f"{seed_row['manuscript_convention_30run_bootstrap_ci_high']:.4f}; P = "
        f"{seed_row['manuscript_convention_30run_wilcoxon_p_value']:.3g}). The pre-registered primary statistic is the "
        f"{len(units)}-unit row above; this line exists so the reader can see both aggregations.",
        "",
        "## Per-run structural diagnostics",
        "",
        "| Unit | Distinct strategies at control | Floor | Mean-field term spread at control | Anchor > spread | Spatial recovery here | Spatial recovery in stored table |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    stored_available = run_diagnostics["spatial_recovery_stored_table"].notna().all()
    for _, row in run_diagnostics.iterrows():
        stored_cell = (f"{row['spatial_recovery_stored_table']:.6f}" if stored_available
                       else "no stored table in this checkout")
        lines.append(
            f"| {row['unit']} | {row['control_strategies_at_equilibrium']} | {row['unperturbed_floor']:.4f} | "
            f"{row['meanfield_term_spread_at_control']:.4f} | {row['anchor_exceeds_meanfield_spread']} | "
            f"{row['spatial_recovery_this_process']:.6f} | {stored_cell} |"
        )
    anchored = runs[(runs[ANCHOR_FACTOR] == default_anchor) & (runs[COUPLING_FACTOR] == "mean-field")]
    identity_units = anchored.groupby("unit")["terminal_labels_equal_perturbed"].all()
    floor_gap = anchored.assign(gap=(anchored["exact_recovery_to_control"] - anchored["unperturbed_floor"]).abs())
    floor_exact = floor_gap.groupby("unit")["gap"].max() <= 1e-12
    identity_count = int(identity_units.sum())
    methods_states = 5
    agreement = "" if identity_count == methods_states else f", which contradicts the {methods_states} the Methods section states"
    if stored_available:
        worst_delta = float(np.nanmax(run_diagnostics["stored_table_delta"].to_numpy(dtype=float)))
        grand_this = float(run_diagnostics["spatial_recovery_this_process"].mean())
        grand_stored = float(run_diagnostics["spatial_recovery_stored_table"].mean())
        faithfulness = (
            f"The anchor-default neighbourhood arm reproduces `run_experiments.benchmark_dataset` exactly (<=1e-15) "
            f"for every unit, so the new harness is a faithful superset of the published arm. It differs from the "
            f"stored `benchmark_equilibrium_recovery.csv` by at most {worst_delta:.2e} per unit (grand mean "
            f"{grand_this:.6f} here vs {grand_stored:.6f} stored, both 0.962 to three decimals), which is the "
            "cross-environment tie-sensitivity documented in `docs/REPRODUCIBILITY.md`. No stored table was "
            "regenerated and no manuscript number changed."
        )
    else:
        faithfulness = (
            "The anchor-default neighbourhood arm reproduces `run_experiments.benchmark_dataset` exactly (<=1e-15) "
            "for every unit. No previously stored benchmark table was found in this checkout, so no drift comparison "
            "is reported; run `run_experiments.py` first to produce one."
        )
    lines += [
        "",
        "## Faithfulness of this harness to the published arm",
        "",
        faithfulness,
        "",
        "## Degenerate-control audit at the manuscript anchor",
        "",
        *degenerate_control_audit(runs, default_anchor),
        "",
        f"Counting behaviour rather than a single-seed spread: the mean-field update is the identity map on every "
        f"seed in {identity_count} of {len(units)} units{agreement}. In the remaining {len(units) - identity_count} "
        f"units the spread exceeds the anchor and individual agents do move, yet exact recovery still equals the "
        f"floor in {int(floor_exact.sum())} of {len(units)} units because restored and displaced labels cancel. The "
        "no-dynamics control therefore holds on the reported metric everywhere, but the mechanism the Methods "
        "section gives for it does not hold everywhere.",
        "",
        "## Verdict against the pre-registered rules",
        "",
        *verdict(contrasts, run_diagnostics, runs),
        "",
        "## Numeric environment stamp",
        "",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report_b(path: Path, transfer: pd.DataFrame, lomo: pd.DataFrame, contrasts: pd.DataFrame, env: dict, default_anchor: float) -> None:
    units = list(dict.fromkeys(transfer["unit"]))
    transferred = transfer["w_origin"] == "transferred"
    self_runs = ~transferred
    anchor_default = transfer[ANCHOR_FACTOR] == default_anchor

    matrix = (
        transfer[anchor_default & self_runs]
        .pivot_table(index="unit", columns="w_source", values="exact_recovery_to_control")
        .reindex(index=units, columns=units)
    )
    transfer_mean = (
        transfer[anchor_default & transferred]
        .groupby(["unit", "w_source"])["exact_recovery_to_control"]
        .mean()
        .unstack("w_source")
        .reindex(index=units, columns=units)
    )
    floors = transfer[anchor_default & self_runs].groupby("unit")["unperturbed_floor"].first().reindex(units)
    margins = transfer[anchor_default & self_runs].groupby("unit")["constant_predictor_recovery"].first().reindex(units)
    self_mean = transfer[anchor_default & self_runs].groupby("unit")["exact_recovery_to_control"].mean().reindex(units)
    transferred_mean = (
        transfer[anchor_default & transferred].groupby("unit")["exact_recovery_to_control"].mean().reindex(units)
    )

    primary = contrasts[contrasts["contrast"] == "B1_transfer_recovery_minus_floor"].iloc[0]
    gap = contrasts[contrasts["contrast"] == "B2_transfer_minus_self_recovery"].iloc[0]
    lomo_gap = contrasts[contrasts["contrast"] == "B6_self_minus_held_out_row_restoration"].iloc[0]

    lines = [
        "# Experiment B - out-of-sample interaction matrix",
        "",
        "Generated by `run_supplementary_experiments.py`; every number below is recomputed on each run.",
        "",
        "## Design as pre-registered",
        "",
        f"- Independent unit: target section ({len(units)} units). Source section and perturbation seed are within-unit repeats.",
        f"- {len(units) * (len(units) - 1)} ordered transfers (both directions for each pair) plus the self-transfer reference.",
        f"- Fixed: k = 6, interaction weight = 0.5, Laplace = 0.5, max rounds = 40, perturbation fraction = 0.05, seeds {PERTURBATION_SEEDS}.",
        f"- Recovery is scored against the target's own unperturbed equilibrium; the two bounding anchors are the floor "
        f"(1 - round(0.05n)/n) and the modal-strategy constant predictor.",
        "- The leave-one-strategy-out estimator was checked to reproduce the engine estimator exactly when nothing is held out.",
        f"- All eight strategies are present in the same order in every run, so the 8x8 matrix transfers without relabelling.",
        "",
        "## Transfer recovery (mean over five perturbation seeds, manuscript anchor)",
        "",
        "Rows are the target section that is being restored; columns are the section whose interaction matrix was frozen and used.",
        "",
        "| Target \\ W from | " + " | ".join(DISPLAY_NAMES[u] for u in units) + " | Its own matrix | Floor | Constant predictor |",
        "| --- | " + " | ".join(["---"] * (len(units) + 3)) + " |",
    ]
    for unit in units:
        cells = " | ".join(
            f"{transfer_mean.loc[unit, source]:.4f}" if pd.notna(transfer_mean.loc[unit, source]) else "  -  "
            for source in units
        )
        lines.append(f"| {DISPLAY_NAMES[unit]} | {cells} | {self_mean[unit]:.4f} | {floors[unit]:.4f} | {margins[unit]:.4f} |")

    lines += [
        "",
        "## Contrasts",
        "",
        "| Family | Role | Contrast | Mean diff | 95% CI | Sign pattern | Wilcoxon P | Holm P (secondaries only) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in contrasts.iterrows():
        lines.append(
            f"| {row['family']} | {row['role']} | {row['contrast']} | {row['mean_paired_difference']:.4f} | "
            f"[{row['bootstrap_ci_low']:.4f}, {row['bootstrap_ci_high']:.4f}] | "
            f"+{row['sign_positive_units']}/-{row['sign_negative_units']}/{row['n_pairs']} | "
            f"{row['wilcoxon_p_value']:.4g} | {holm_cell(row['holm_adjusted_p_value'])} |"
        )
    lines += ["", "Per-unit values of the primary contrast:", ""]
    for part in str(primary["per_unit_values"]).split(";"):
        name, value = part.split("=")
        lines.append(f"- {name}: {float(value):+.4f}")

    lomo_default = lomo[lomo[ANCHOR_FACTOR] == 0.0]
    lomo_table = lomo_default.pivot_table(
        index=["unit", "held_out_strategy"], columns="w_origin", values="restoration_of_held_out_spots"
    ).reset_index()
    chance = lomo_default.groupby("unit")["random_choice_baseline"].first()
    lines += [
        "",
        "## Leave-one-strategy-out restoration at anchor 0",
        "",
        "With the held-out strategy's own interaction row suppressed to the smoothing prior, and the memory anchor removed, "
        "restoration of that strategy's perturbed spots is driven by everything except its own row.",
        "",
        "| Unit | Held-out strategy | Own row present | Own row removed | Chance restoration |",
        "| --- | --- | --- | --- | --- |",
    ]
    lomo_table["unit"] = pd.Categorical(lomo_table["unit"], categories=units, ordered=True)
    lomo_table = lomo_table.sort_values(["unit", "held_out_strategy"])
    for _, row in lomo_table.iterrows():
        lines.append(
            f"| {row['unit']} | {row['held_out_strategy']} | {row['self']:.4f} | {row['held_out_row']:.4f} | "
            f"{chance[row['unit']]:.4f} |"
        )

    lines += ["", "## Verdict against the pre-registered rules", ""]
    if int(primary["sign_positive_units"]) == len(units) and float(primary["bootstrap_ci_low"]) > 0:
        lines.append(
            f"- Transfer restored {primary['mean_paired_difference']:+.4f} above the floor, positive in "
            f"{int(primary['sign_positive_units'])} of {len(units)} target sections (95% CI "
            f"{primary['bootstrap_ci_low']:.4f} to {primary['bootstrap_ci_high']:.4f}). A transferred matrix therefore "
            f"does carry restoring information, though it recovers {abs(gap['mean_paired_difference']):.4f} less than "
            f"the section's own matrix."
        )
    else:
        lines.append(
            f"- Pre-registered failure mode: transfer restored {primary['mean_paired_difference']:+.4f} relative to the "
            f"floor, positive in only {int(primary['sign_positive_units'])} of {len(units)} target sections (95% CI "
            f"{primary['bootstrap_ci_low']:.4f} to {primary['bootstrap_ci_high']:.4f}). The reported 0.962 is therefore "
            "a within-section self-consistency statistic, and the robustness language in the abstract and Results must "
            "be rewritten to say so."
        )
    lines += [
        f"- Generalisation gap (B2): {gap['mean_paired_difference']:+.4f}, sign pattern "
        f"+{int(gap['sign_positive_units'])}/-{int(gap['sign_negative_units'])}/{int(gap['n_pairs'])}, Holm P = "
        f"{gap['holm_adjusted_p_value']:.4g}.",
        f"- Removing the held-out strategy's own interaction row changed restoration by "
        f"{lomo_gap['mean_paired_difference']:+.4f} (B6, Holm P = {lomo_gap['holm_adjusted_p_value']:.4g}). "
        "If this is not clearly positive, the restoration that survives leave-one-out is being supplied by the column "
        "structure and the global marginal, which the held-out strategy's own row was never the sole source of.",
        "- The pre-registration named partial or negative transfer as the most likely outcome of the three experiments; "
        "whichever branch above fired is the reported result and no re-tuning was performed.",
    ]
    lines += ["", "## Numeric environment stamp", ""]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_report_c(path: Path, runs: pd.DataFrame, contrasts: pd.DataFrame, env: dict) -> None:
    units = list(dict.fromkeys(runs["unit"]))
    arms = ["perturbed_input"] + BASELINE_IDS + ["mrf_synchronous", "game_anchor_zero", "game_anchor_default"]

    def pivot_for(origin: str, column: str) -> pd.DataFrame:
        subset = runs[runs["input_origin"] == origin]
        means = subset.groupby(["unit", "arm"], as_index=False)[column].mean()
        return means.pivot(index="unit", columns="arm", values=column).reindex(index=units, columns=arms)

    equilibrium = pivot_for("model_equilibrium", "exact_recovery_to_reference_state")
    observed_race = pivot_for("observed_reference", "exact_recovery_to_reference_state")
    restored_equilibrium = pivot_for("model_equilibrium", "restoration_of_corrupted_spots")
    restored_observed = pivot_for("observed_reference", "restoration_of_corrupted_spots")

    primary = contrasts[contrasts["contrast"] == "C1_game_minus_best_baseline"].iloc[0]
    fair = contrasts[contrasts["contrast"] == "C5_game_minus_best_baseline_fair_race"].iloc[0]
    parity = contrasts[contrasts["contrast"] == "C2_game_minus_mrf_icm"].iloc[0]
    subset_primary = contrasts[contrasts["contrast"] == "C7_game_minus_best_baseline_corrupted_subset"].iloc[0]
    subset_fair = contrasts[contrasts["contrast"] == "C8_game_minus_best_baseline_corrupted_subset_fair_race"].iloc[0]
    copy_equilibrium = contrasts[contrasts["contrast"] == "C9_game_minus_copying_the_input"].iloc[0]
    copy_fair = contrasts[contrasts["contrast"] == "C10_game_minus_copying_the_input_fair_race"].iloc[0]
    best_per_unit = str(primary["best_baseline_per_unit"])

    def table(frame: pd.DataFrame) -> list[str]:
        out = [
            "| Unit | " + " | ".join(arms) + " |",
            "| --- | " + " | ".join(["---"] * len(arms)) + " |",
        ]
        for unit in units:
            out.append(f"| {DISPLAY_NAMES[unit]} | " + " | ".join(f"{frame.loc[unit, arm]:.4f}" for arm in arms) + " |")
        return out

    lines = [
        "# Experiment C - same-task baselines",
        "",
        "Generated by `run_supplementary_experiments.py`; every number below is recomputed on each run.",
        "",
        "## What this is and what it is not",
        "",
        "Task: given a labelling in which 5% of spots have been randomly corrupted, together with the coordinate-derived "
        "k-nearest-neighbour graph, produce a labelling; score exact agreement with the reference state.",
        "",
        "The five comparators are faithful reimplementations of standard approaches from their textbook definitions in "
        "numpy. They are **not** published tools run at their own defaults: `SPARK`, `GraphSpaRC`, `HiSOF` and `BayesSpace` "
        "are the comparisons a reviewer will want, they are not installed on this machine, and they have not been "
        "simulated or quoted from memory. This experiment is therefore titled same-task baselines and must not be "
        "described as a state-of-the-art comparison.",
        "",
        "Information each arm is allowed, which matters because the game is not information-free:",
        "",
    ]
    for arm in arms:
        lines.append(f"- `{arm}`: {ARM_INFORMATION[arm]}")

    lines += [
        "",
        "## Round 1: the corrupted input is the model's own equilibrium (the manuscript's recovery metric)",
        "",
        *table(equilibrium),
        "",
        "## Round 2: the corrupted input is the observed Real-ST labelling (the fair race)",
        "",
        "In this round no arm is being asked to reproduce its own fixed point, which is the structural advantage the "
        "first round gives the game.",
        "",
        *table(observed_race),
        "",
        "## Restoration of the corrupted spots only",
        "",
        "First round, then second round:",
        "",
        *table(restored_equilibrium),
        "",
        *table(restored_observed),
        "",
        "## Contrasts",
        "",
        "| Reference state | Role | Contrast | Mean diff | 95% CI | Sign pattern | Wilcoxon P | Holm P (secondaries only) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in contrasts.iterrows():
        lines.append(
            f"| {row['reference_state']} | {row['role']} | {row['contrast']} | {row['mean_paired_difference']:.4f} | "
            f"[{row['bootstrap_ci_low']:.4f}, {row['bootstrap_ci_high']:.4f}] | "
            f"+{row['sign_positive_units']}/-{row['sign_negative_units']}/{row['n_pairs']} | "
            f"{row['wilcoxon_p_value']:.4g} | {holm_cell(row['holm_adjusted_p_value'])} |"
        )
    lines += [
        "",
        "Strongest baseline on each unit, first round: " + best_per_unit.replace(";", "; ") + ".",
        "Strongest baseline on each unit, second round: " + str(fair["best_baseline_per_unit"]).replace(";", "; ") + ".",
        "",
        "## Verdict against the pre-registered rules",
        "",
    ]
    wins = int(primary["sign_positive_units"])
    if wins == len(units):
        lines.append(
            f"- Pre-registered criterion met: the game beat every baseline on every unit, by "
            f"{primary['mean_paired_difference']:.4f} on average (95% CI {primary['bootstrap_ci_low']:.4f} to "
            f"{primary['bootstrap_ci_high']:.4f})."
        )
    else:
        lines.append(
            f"- Pre-registered criterion **not** met: the game beat the strongest baseline on {wins} of {len(units)} "
            f"units (mean margin {primary['mean_paired_difference']:.4f}, 95% CI {primary['bootstrap_ci_low']:.4f} to "
            f"{primary['bootstrap_ci_high']:.4f}). The criterion was that the game must beat all baselines, not a "
            "subset, so predictive superiority cannot be claimed."
        )
    lines.append(
        f"- Parity check against the arm that shares the game's interaction matrix (C2): "
        f"{parity['mean_paired_difference']:+.4f}, positive in {int(parity['sign_positive_units'])} of {len(units)} "
        f"units, Holm P = {holm_cell(parity['holm_adjusted_p_value'])}."
    )
    fair_wins = int(fair["sign_positive_units"])
    lines.append(
        f"- On the fair-race round the game beat every baseline on {fair_wins} of {len(units)} units by "
        f"{fair['mean_paired_difference']:.4f} (95% CI {fair['bootstrap_ci_low']:.4f} to "
        f"{fair['bootstrap_ci_high']:.4f}), so the win over the reimplemented baselines does not depend on scoring "
        "every method against the game's own fixed point."
        if fair_wins == len(units)
        else (
            f"- On the fair-race round the game beat every baseline on only {fair_wins} of {len(units)} units by "
            f"{fair['mean_paired_difference']:.4f} (95% CI {fair['bootstrap_ci_low']:.4f} to "
            f"{fair['bootstrap_ci_high']:.4f}), so the first round's margin was partly an artefact of scoring every "
            "method against the game's own fixed point."
        )
    )
    for label, row in (("C7", subset_primary), ("C8", subset_fair)):
        wins = int(row["sign_positive_units"])
        lines.append(
            f"- {label} (post hoc, added only after the primary result was known, because the headline metric credits "
            f"every arm for the 95% of spots it was handed): on the corrupted 5% alone the game beat the strongest "
            f"baseline on {wins} of {len(units)} units, margin {row['mean_paired_difference']:+.4f} (95% CI "
            f"{row['bootstrap_ci_low']:+.4f} to {row['bootstrap_ci_high']:+.4f})."
        )
    for label, row, what in (("C9", copy_equilibrium, "the model's own equilibrium"), ("C10", copy_fair, "the observed Real-ST labelling")):
        wins = int(row["sign_positive_units"])
        lines.append(
            f"- {label} (post hoc): against the no-method option of returning the corrupted input unchanged, scored "
            f"against {what}, the game won on {wins} of {len(units)} units, margin "
            f"{row['mean_paired_difference']:+.4f} (95% CI {row['bootstrap_ci_low']:+.4f} to "
            f"{row['bootstrap_ci_high']:+.4f})."
        )
    lines.append(
        "- Read together: the game is the best of these arms at reproducing the state its own dynamics define, and it "
        "is worse than a neighbour vote at the only part of the task that is real inference - the spots whose labels "
        "were destroyed. The manuscript may claim a reproducible counterfactual equilibrium layer on a same-task "
        "benchmark; it may not claim predictive denoising superiority."
    )
    parity_positive = int(parity["sign_positive_units"]) == len(units) and float(parity["bootstrap_ci_low"]) > 0
    equivalent = runs["mrf_synchronous_equals_anchor_free_game"]
    lines.append(
        f"- Structural finding worth stating in the paper: synchronous best-response updates on the same MRF energy "
        f"reproduced the anchor-free game label-for-label in {int(equivalent.sum())} of {len(equivalent)} runs. The "
        "engine with its memory anchor removed **is** a multinomial MRF optimised by synchronous iterated conditional "
        "modes, so the anchor is the entire difference between this model and a standard MRF smoother, and the "
        "comparison is not five independent methods plus one."
    )
    if not parity_positive:
        lines.append(
            "- Because that margin is not consistently positive, the pre-registered consequence applies: what the game "
            "adds over a multinomial MRF solved by iterated conditional modes is the synchronous counterfactual update "
            "and the dose/path/basin apparatus, not predictive accuracy, and the Contribution paragraph has to be "
            "rewritten to say exactly that."
        )
    lines += [
        "- The corrupted-spot column is the sharpest read on denoising skill: it isolates the 5% the task is actually "
        "about, instead of diluting it against the 95% every arm can copy.",
        "",
        "## Numeric environment stamp",
        "",
    ]
    for key, value in env.items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve()
    config = load_config(Path(args.config).resolve())
    table_dir = Path(args.output_dir).resolve() / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    if args.compare_repeats:
        return compare_repeats(table_dir, args.compare_repeats)

    env = numeric_environment()
    suffix = "" if args.run_index == 1 else f".run{args.run_index}"
    pd.DataFrame([env]).to_csv(table_dir / f"supplementary_experiment_{args.experiment}_environment{suffix}.csv", index=False)
    states = [state_from_config(root, entry) for entry in config["datasets"]]

    if args.experiment == "A":
        runs, contrasts, run_diagnostics = experiment_a(states, config)
        runs.to_csv(table_dir / f"supplementary_experiment_A_runs{suffix}.csv", index=False)
        contrasts.to_csv(table_dir / f"supplementary_experiment_A_contrasts{suffix}.csv", index=False)
        run_diagnostics.to_csv(table_dir / f"supplementary_experiment_A_diagnostics{suffix}.csv", index=False)
        if args.run_index == 1:
            write_report_a(HERE / "outputs" / "SUPPLEMENTARY_EXPERIMENT_A.md", runs, contrasts, run_diagnostics, env)
    elif args.experiment == "B":
        transfer, lomo, contrasts = experiment_b(states, config)
        transfer.to_csv(table_dir / f"supplementary_experiment_B_transfer{suffix}.csv", index=False)
        lomo.to_csv(table_dir / f"supplementary_experiment_B_lomo{suffix}.csv", index=False)
        contrasts.to_csv(table_dir / f"supplementary_experiment_B_contrasts{suffix}.csv", index=False)
        if args.run_index == 1:
            write_report_b(
                HERE / "outputs" / "SUPPLEMENTARY_EXPERIMENT_B.md",
                transfer,
                lomo,
                contrasts,
                env,
                float(config["memory_weight"]),
            )
    else:
        runs, contrasts = experiment_c(states, config)
        runs.to_csv(table_dir / f"supplementary_experiment_C_runs{suffix}.csv", index=False)
        contrasts.to_csv(table_dir / f"supplementary_experiment_C_contrasts{suffix}.csv", index=False)
        if args.run_index == 1:
            write_report_c(HERE / "outputs" / "SUPPLEMENTARY_EXPERIMENT_C.md", runs, contrasts, env)

    print(f"experiment={args.experiment} units={len(states)} contrasts={len(contrasts)}")
    print(
        contrasts[
            ["role", "contrast", "mean_paired_difference", "sign_positive_units", "n_pairs", "wilcoxon_p_value", "holm_adjusted_p_value"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
