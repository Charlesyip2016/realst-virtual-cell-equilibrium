#!/usr/bin/env python
"""Run the virtual-cell strategy-equilibrium upgrade experiments."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE
sys.path.insert(0, str(HERE))

from src.equilibrium_engine import (  # noqa: E402
    DatasetState,
    EmpiricalSpatialEquilibriumModel,
    greedy_basin_labels,
    jensen_shannon_distance,
    load_dataset_state,
    normalized_entropy,
    strategy_fractions,
)


DISPLAY_NAMES = {
    "breast_visium": "Breast A1",
    "breast_visium_a2": "Breast A2",
    "prostate_h5ad": "Prostate",
    "colorectal_h5ad": "CRC HD",
    "colorectal_visium_hd_public": "CRC HD technical",
    "colon_visium_hd_fresh_frozen_public": "Colon HD FF",
}
TECHNICAL_DUPLICATES = {"colorectal_visium_hd_public"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(PROJECT_ROOT))
    parser.add_argument("--config", default=str(HERE / "config" / "datasets.json"))
    parser.add_argument("--output-dir", default=str(HERE / "outputs"))
    parser.add_argument("--max-datasets", type=int, default=None, help="Optional smoke-test limit")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def state_from_config(root: Path, entry: dict) -> DatasetState:
    observed = load_dataset_state(
        root=root,
        name=entry["name"],
        coordinates_path=entry["coordinates"],
        history_path=entry["history"],
        source_group=entry["source_group"],
        replication_type=entry["replication_type"],
    )
    return DatasetState(
        name=observed.name,
        coordinates=observed.coordinates,
        spot_ids=observed.spot_ids,
        initial_labels=observed.observed_final_labels.copy(),
        observed_final_labels=observed.observed_final_labels.copy(),
        strategies=observed.strategies,
        source_group=observed.source_group,
        replication_type=observed.replication_type,
        initial_hash=observed.initial_hash,
    )


def build_model(state: DatasetState, config: dict, k: int | None = None) -> EmpiricalSpatialEquilibriumModel:
    return EmpiricalSpatialEquilibriumModel(
        state,
        k=int(config["default_k"] if k is None else k),
        memory_weight=float(config["memory_weight"]),
        interaction_weight=float(config["interaction_weight"]),
    )


def result_metrics(
    model: EmpiricalSpatialEquilibriumModel,
    result,
    reference_fractions: np.ndarray,
    target_strategy: str | None = None,
) -> dict[str, float | int | bool]:
    observed = strategy_fractions(model.state.observed_final_labels, model.n_strategies)
    center = model.center_mask()
    target_index = model.state.strategies.index(target_strategy) if target_strategy in model.state.strategies else None
    row: dict[str, float | int | bool] = {
        "rounds": result.rounds,
        "converged": result.converged,
        "cycle_length": result.cycle_length,
        "terminal_change_fraction": result.terminal_change_fraction,
        "terminal_entropy": normalized_entropy(result.fractions),
        "jsd_to_observed_realst_terminal": jensen_shannon_distance(result.fractions, observed),
        "jsd_to_control_equilibrium": jensen_shannon_distance(result.fractions, reference_fractions),
        "assignment_accuracy_to_observed_realst_terminal": float(np.mean(result.labels == model.state.observed_final_labels)),
        "l1_shift_from_control_equilibrium": float(np.abs(result.fractions - reference_fractions).sum()),
    }
    if target_index is not None:
        row.update(
            {
                "target_fraction": float(result.fractions[target_index]),
                "target_center_fraction": float(np.mean(result.labels[center] == target_index)),
                "target_periphery_fraction": float(np.mean(result.labels[~center] == target_index)),
            }
        )
    return row


def benchmark_dataset(state: DatasetState, config: dict) -> tuple[list[dict], list[dict]]:
    k = int(config["default_k"])
    model = build_model(state, config, k)
    control = model.simulate(max_rounds=config["max_rounds"])
    reference = control.fractions
    rows: list[dict] = []

    rows.append({"dataset": state.name, "benchmark": "spatial_unperturbed_control", "seed": 0, "k": k, **result_metrics(model, control, reference)})
    recovery_seeds = [7, 17, 29, 43, 61]
    for seed in recovery_seeds:
        perturbed = model.perturb_labels(control.labels, float(config["stability_fraction"]), seed)
        for mode in ["spatial", "no_spatial", "no_interaction", "static"]:
            result = model.simulate(initial_labels=perturbed, max_rounds=config["max_rounds"], mode=mode)
            rows.append(
                {
                    "dataset": state.name,
                    "benchmark": f"{mode}_recovery",
                    "seed": seed,
                    "k": k,
                    "exact_recovery_to_control": float(np.mean(result.labels == control.labels)),
                    **result_metrics(model, result, reference),
                }
            )
        result = model.simulate(
            initial_labels=perturbed,
            max_rounds=config["max_rounds"],
            mode="random_edges",
            random_seed=seed,
        )
        rows.append(
            {
                "dataset": state.name,
                "benchmark": "random_edges_recovery",
                "seed": seed,
                "k": k,
                "exact_recovery_to_control": float(np.mean(result.labels == control.labels)),
                **result_metrics(model, result, reference),
            }
        )

    rng = np.random.default_rng(20260711)
    for seed in [71, 83, 97, 109, 127]:
        permuted = rng.permutation(state.initial_labels)
        null_state = DatasetState(
            name=state.name,
            coordinates=state.coordinates,
            spot_ids=state.spot_ids,
            initial_labels=permuted,
            observed_final_labels=state.observed_final_labels,
            strategies=state.strategies,
            source_group=state.source_group,
            replication_type=state.replication_type,
            initial_hash=f"permuted_{seed}",
        )
        null_model = build_model(null_state, config, k)
        perturbed = null_model.perturb_labels(permuted, float(config["stability_fraction"]), seed)
        result = null_model.simulate(initial_labels=perturbed, max_rounds=config["max_rounds"])
        rows.append(
            {
                "dataset": state.name,
                "benchmark": "permuted_strategy_labels_recovery",
                "seed": seed,
                "k": k,
                "exact_recovery_to_control": float(np.mean(result.labels == control.labels)),
                **result_metrics(null_model, result, reference),
            }
        )

    sensitivity: list[dict] = []
    for k_value in config["k_sensitivity"]:
        k_model = build_model(state, config, int(k_value))
        result = k_model.simulate(max_rounds=config["max_rounds"])
        sensitivity.append(
            {
                "dataset": state.name,
                "k": int(k_value),
                **result_metrics(k_model, result, reference),
            }
        )
    return rows, sensitivity


def independent_dose_scan(state: DatasetState, config: dict) -> tuple[list[dict], list[dict]]:
    model = build_model(state, config)
    control = model.simulate(max_rounds=config["max_rounds"])
    rows: list[dict] = []
    for strategy in state.strategies:
        for dose in config["doses"]:
            result = model.simulate(strategy_bias={strategy: float(dose)}, max_rounds=config["max_rounds"])
            rows.append(
                {
                    "dataset": state.name,
                    "source_group": state.source_group,
                    "replication_type": state.replication_type,
                    "strategy": strategy,
                    "dose": float(dose),
                    "path_direction": "independent",
                    **{
                        f"fraction_{candidate}": float(result.fractions[index])
                        for index, candidate in enumerate(state.strategies)
                    },
                    **result_metrics(model, result, control.fractions, strategy),
                }
            )

    path_rows: list[dict] = []
    for strategy in state.strategies:
        for direction, ordered_doses in [
            ("ascending", sorted(config["doses"])),
            ("descending", sorted(config["doses"], reverse=True)),
        ]:
            labels = state.initial_labels.copy()
            for dose in ordered_doses:
                result = model.simulate(
                    initial_labels=labels,
                    strategy_bias={strategy: float(dose)},
                    max_rounds=config["max_rounds"],
                )
                labels = result.labels.copy()
                path_rows.append(
                    {
                        "dataset": state.name,
                        "strategy": strategy,
                        "dose": float(dose),
                        "path_direction": direction,
                        **result_metrics(model, result, control.fractions, strategy),
                    }
                )
    return rows, path_rows


def stability_and_basins(state: DatasetState, config: dict) -> tuple[list[dict], list[dict], dict]:
    model = build_model(state, config)
    control = model.simulate(max_rounds=config["max_rounds"])
    stability: list[dict] = []
    for seed in config["stability_seeds"]:
        perturbed = model.perturb_labels(control.labels, config["stability_fraction"], int(seed))
        recovered = model.simulate(initial_labels=perturbed, max_rounds=config["max_rounds"])
        stability.append(
            {
                "dataset": state.name,
                "seed": int(seed),
                "perturbation_fraction": float(config["stability_fraction"]),
                "exact_label_recovery_fraction": float(np.mean(recovered.labels == control.labels)),
                "composition_jsd_to_control": jensen_shannon_distance(recovered.fractions, control.fractions),
                "converged": recovered.converged,
                "cycle_length": recovered.cycle_length,
                "rounds": recovered.rounds,
            }
        )

    basin_runs: list[dict] = []
    compositions: list[np.ndarray] = []
    for fraction in config["basin_perturbation_fractions"]:
        seeds = [0] if float(fraction) == 0.0 else config["basin_seeds"]
        for seed in seeds:
            initial = model.perturb_labels(state.initial_labels, float(fraction), int(seed))
            result = model.simulate(initial_labels=initial, max_rounds=config["max_rounds"])
            compositions.append(result.fractions)
            basin_runs.append(
                {
                    "dataset": state.name,
                    "initial_perturbation_fraction": float(fraction),
                    "seed": int(seed),
                    "converged": result.converged,
                    "cycle_length": result.cycle_length,
                    "rounds": result.rounds,
                    "terminal_entropy": normalized_entropy(result.fractions),
                    "composition_jsd_to_observed_initial_control": jensen_shannon_distance(result.fractions, control.fractions),
                }
            )
    labels = greedy_basin_labels(compositions, threshold=0.08)
    for row, basin_label in zip(basin_runs, labels):
        row["basin_id"] = int(basin_label)
    counts = Counter(labels.tolist())
    probabilities = np.array(list(counts.values()), dtype=float) / max(1, len(labels))
    summary = {
        "dataset": state.name,
        "n_initial_conditions": len(labels),
        "n_equilibrium_basins": len(counts),
        "dominant_basin_fraction": float(probabilities.max()) if len(probabilities) else 0.0,
        "basin_entropy": float(-np.sum(probabilities * np.log(probabilities)) / np.log(len(probabilities))) if len(probabilities) > 1 else 0.0,
        "max_terminal_jsd_from_control": float(max(row["composition_jsd_to_observed_initial_control"] for row in basin_runs)),
    }
    return stability, basin_runs, summary


def summarize_dose_response(dose_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    independent = dose_df[dose_df["path_direction"] == "independent"]
    for (dataset, strategy), group in independent.groupby(["dataset", "strategy"]):
        group = group.sort_values("dose")
        rho, p_value = spearmanr(group["dose"], group["target_fraction"])
        differences = np.abs(np.diff(group["target_fraction"].to_numpy(dtype=float)))
        dose_values = group["dose"].to_numpy(dtype=float)
        jump_index = int(np.argmax(differences)) if len(differences) else 0
        rows.append(
            {
                "dataset": dataset,
                "source_group": group["source_group"].iloc[0],
                "replication_type": group["replication_type"].iloc[0],
                "strategy": strategy,
                "spearman_rho_dose_target_fraction": float(rho) if not math.isnan(rho) else 0.0,
                "spearman_p_value": float(p_value) if not math.isnan(p_value) else 1.0,
                "target_fraction_dynamic_range": float(group["target_fraction"].max() - group["target_fraction"].min()),
                "max_adjacent_fraction_jump": float(differences[jump_index]) if len(differences) else 0.0,
                "largest_jump_midpoint_dose": float((dose_values[jump_index] + dose_values[jump_index + 1]) / 2) if len(differences) else 0.0,
                "max_l1_equilibrium_shift": float(group["l1_shift_from_control_equilibrium"].max()),
                "any_nonconvergence": bool((~group["converged"].astype(bool)).any()),
            }
        )
    return pd.DataFrame(rows)


def summarize_ecological_endpoints(dose_df: pd.DataFrame) -> pd.DataFrame:
    independent = dose_df[dose_df["path_direction"] == "independent"].copy()
    for strategy in ["attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress"]:
        column = f"fraction_{strategy}"
        if column not in independent:
            independent[column] = 0.0
    independent["endpoint_malignant_expansion"] = independent["fraction_proliferate"] + independent["fraction_invade"]
    independent["endpoint_immune_pressure"] = independent["fraction_attack"]
    independent["endpoint_stromal_barrier"] = independent["fraction_support"] + independent["fraction_suppress"] + independent["fraction_resist"]
    independent["endpoint_dormancy"] = independent["fraction_dormant"]
    independent["endpoint_ecological_diversity"] = independent["terminal_entropy"]
    endpoint_columns = [column for column in independent.columns if column.startswith("endpoint_")]
    rows: list[dict] = []
    for (dataset, perturbed_strategy), group in independent.groupby(["dataset", "strategy"]):
        group = group.sort_values("dose")
        dose_values = group["dose"].to_numpy(dtype=float)
        for endpoint_column in endpoint_columns:
            endpoint_values = group[endpoint_column].to_numpy(dtype=float)
            rho, p_value = spearmanr(dose_values, endpoint_values)
            differences = np.abs(np.diff(endpoint_values))
            jump_index = int(np.argmax(differences)) if len(differences) else 0
            rows.append(
                {
                    "dataset": dataset,
                    "source_group": group["source_group"].iloc[0],
                    "replication_type": group["replication_type"].iloc[0],
                    "perturbed_strategy": perturbed_strategy,
                    "endpoint": endpoint_column.removeprefix("endpoint_"),
                    "spearman_rho": float(rho) if not math.isnan(rho) else 0.0,
                    "spearman_p_value": float(p_value) if not math.isnan(p_value) else 1.0,
                    "endpoint_dynamic_range": float(endpoint_values.max() - endpoint_values.min()),
                    "max_adjacent_endpoint_jump": float(differences[jump_index]) if len(differences) else 0.0,
                    "largest_jump_midpoint_dose": float((dose_values[jump_index] + dose_values[jump_index + 1]) / 2) if len(differences) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def summarize_hysteresis(path_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for (dataset, strategy, dose), group in path_df.groupby(["dataset", "strategy", "dose"]):
        values = group.set_index("path_direction")["target_fraction"].to_dict()
        if "ascending" not in values or "descending" not in values:
            continue
        rows.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "dose": float(dose),
                "ascending_target_fraction": float(values["ascending"]),
                "descending_target_fraction": float(values["descending"]),
                "hysteresis_gap": abs(float(values["ascending"]) - float(values["descending"])),
            }
        )
    return pd.DataFrame(rows)


def independent_dataset_metadata(states: list[DatasetState]) -> pd.DataFrame:
    metadata = pd.DataFrame(
        [
            {
                "dataset": state.name,
                "source_group": state.source_group,
                "replication_type": state.replication_type,
                "initial_hash": state.initial_hash,
            }
            for state in states
        ]
    )
    return metadata[metadata["replication_type"] != "technical_reproduction"].drop_duplicates("initial_hash")


def cross_cohort_replication(endpoint_summary: pd.DataFrame, states: list[DatasetState]) -> pd.DataFrame:
    unique_metadata = independent_dataset_metadata(states)
    filtered = endpoint_summary.merge(unique_metadata[["dataset", "source_group"]], on=["dataset", "source_group"], how="inner")
    rows: list[dict] = []
    for (source_group, strategy, endpoint), group in filtered.groupby(["source_group", "perturbed_strategy", "endpoint"]):
        signs = np.sign(group["spearman_rho"].to_numpy(dtype=float))
        nonzero = signs[signs != 0]
        concordance = float(max(np.mean(nonzero > 0), np.mean(nonzero < 0))) if len(nonzero) else 0.0
        rows.append(
            {
                "source_group": source_group,
                "perturbed_strategy": strategy,
                "endpoint": endpoint,
                "n_independent_datasets": int(group["dataset"].nunique()),
                "direction_concordance": concordance,
                "median_dose_response_rho": float(group["spearman_rho"].median()),
                "median_dynamic_range": float(group["endpoint_dynamic_range"].median()),
                "datasets": ";".join(sorted(group["dataset"].unique())),
            }
        )
    return pd.DataFrame(rows)


def cross_cohort_strategy_rank_concordance(endpoint_summary: pd.DataFrame, states: list[DatasetState]) -> pd.DataFrame:
    unique_metadata = independent_dataset_metadata(states)
    filtered = endpoint_summary.merge(unique_metadata[["dataset", "source_group"]], on=["dataset", "source_group"], how="inner")
    rows: list[dict] = []
    for (source_group, endpoint), group in filtered.groupby(["source_group", "endpoint"]):
        datasets = sorted(group["dataset"].unique())
        for left, right in itertools.combinations(datasets, 2):
            left_values = group[group["dataset"] == left].set_index("perturbed_strategy")["endpoint_dynamic_range"]
            right_values = group[group["dataset"] == right].set_index("perturbed_strategy")["endpoint_dynamic_range"]
            shared = sorted(set(left_values.index) & set(right_values.index))
            if len(shared) < 3:
                continue
            rho, p_value = spearmanr(left_values.loc[shared], right_values.loc[shared])
            left_top = str(left_values.idxmax())
            right_top = str(right_values.idxmax())
            rows.append(
                {
                    "source_group": source_group,
                    "endpoint": endpoint,
                    "dataset_left": left,
                    "dataset_right": right,
                    "n_shared_strategies": len(shared),
                    "strategy_sensitivity_rank_rho": float(rho) if not math.isnan(rho) else 0.0,
                    "rank_p_value": float(p_value) if not math.isnan(p_value) else 1.0,
                    "left_top_strategy": left_top,
                    "right_top_strategy": right_top,
                    "top_strategy_match": left_top == right_top,
                }
            )
    return pd.DataFrame(rows)


def save_figures(
    out_dir: Path,
    dose_summary: pd.DataFrame,
    benchmark: pd.DataFrame,
    stability: pd.DataFrame,
    basin_summary: pd.DataFrame,
    replication: pd.DataFrame,
    rank_replication: pd.DataFrame,
) -> None:
    import matplotlib.pyplot as plt

    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    figure_dose = dose_summary[~dose_summary["dataset"].isin(TECHNICAL_DUPLICATES)].copy()
    pivot = figure_dose.pivot(index="dataset", columns="strategy", values="target_fraction_dynamic_range").fillna(0)
    pivot.index = [DISPLAY_NAMES.get(value, value) for value in pivot.index]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    image = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_title("Strategy dose-response dynamic range across spatial cohorts")
    fig.colorbar(image, ax=ax, label="Terminal target-fraction range")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure1_strategy_dose_response.png", dpi=300)
    fig.savefig(figure_dir / "figure1_strategy_dose_response.pdf")
    plt.close(fig)

    figure_benchmark = benchmark[~benchmark["dataset"].isin(TECHNICAL_DUPLICATES)].copy()
    benchmark_summary = figure_benchmark.groupby(["dataset", "benchmark"], as_index=False)["jsd_to_observed_realst_terminal"].mean()
    bench_pivot = benchmark_summary.pivot(index="dataset", columns="benchmark", values="jsd_to_observed_realst_terminal")
    bench_pivot.index = [DISPLAY_NAMES.get(value, value) for value in bench_pivot.index]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    image = axes[0].imshow(bench_pivot.fillna(0).to_numpy(), aspect="auto", cmap="magma_r")
    axes[0].set_xticks(range(len(bench_pivot.columns)), bench_pivot.columns, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(bench_pivot.index)), bench_pivot.index)
    axes[0].set_title("Perturbed-equilibrium recovery benchmark")
    fig.colorbar(image, ax=axes[0], label="JSD to saved Real-ST terminal")

    stab = stability[~stability["dataset"].isin(TECHNICAL_DUPLICATES)].groupby("dataset", as_index=False).agg(recovery=("exact_label_recovery_fraction", "mean"), jsd=("composition_jsd_to_control", "mean"))
    stab["display_name"] = stab["dataset"].map(lambda value: DISPLAY_NAMES.get(value, value))
    axes[1].barh(stab["display_name"], stab["recovery"], color="#2a9d8f")
    axes[1].set_xlim(0, 1)
    axes[1].set_title("Recovery after 5% terminal perturbation")
    axes[1].set_xlabel("Exact label recovery fraction")

    basin_view = basin_summary[~basin_summary["dataset"].isin(TECHNICAL_DUPLICATES)].copy()
    basin_view["display_name"] = basin_view["dataset"].map(lambda value: DISPLAY_NAMES.get(value, value))
    axes[2].barh(basin_view["display_name"], basin_view["n_equilibrium_basins"], color="#e76f51")
    axes[2].set_title("Empirical equilibrium basins")
    axes[2].set_xlabel("Basins across perturbed initial states")
    fig.savefig(figure_dir / "figure2_benchmark_stability_basins.png", dpi=300)
    fig.savefig(figure_dir / "figure2_benchmark_stability_basins.pdf")
    plt.close(fig)

    # --max-datasets 1 removes every cross-cohort comparison, and the empty frame then has no
    # rank column to sort by; the documented smoke-test flag failed here before the guard.
    replicated = rank_replication.copy()
    if not replicated.empty:
        replicated = replicated.sort_values("strategy_sensitivity_rank_rho")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    if not replicated.empty:
        labels = replicated["source_group"] + ":" + replicated["endpoint"]
        colors = ["#2a9d8f" if value >= 0.5 else "#e76f51" for value in replicated["strategy_sensitivity_rank_rho"]]
        ax.barh(labels, replicated["strategy_sensitivity_rank_rho"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-1, 1)
    ax.set_title("Cross-cohort concordance of strategy sensitivity rankings")
    ax.set_xlabel("Spearman rank correlation")
    fig.tight_layout()
    fig.savefig(figure_dir / "figure3_cross_cohort_replication.png", dpi=300)
    fig.savefig(figure_dir / "figure3_cross_cohort_replication.pdf")
    plt.close(fig)


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 30) -> str:
    view = df.loc[:, [column for column in columns if column in df.columns]].head(max_rows).copy()
    for column in view.select_dtypes(include=["float"]).columns:
        view[column] = view[column].map(lambda value: f"{value:.4f}")
    headers = list(view.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in view.astype(str).to_dict("records"):
        lines.append("| " + " | ".join(row[column].replace("|", "\\|") for column in headers) + " |")
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    states: list[DatasetState],
    dose_summary: pd.DataFrame,
    hysteresis: pd.DataFrame,
    benchmark: pd.DataFrame,
    stability: pd.DataFrame,
    basin_summary: pd.DataFrame,
    replication: pd.DataFrame,
    rank_replication: pd.DataFrame,
) -> None:
    independent = [state for state in states if state.replication_type != "technical_reproduction"]
    benchmark_recovery = benchmark[benchmark["benchmark"].str.endswith("_recovery")].copy()
    best_benchmark = (
        benchmark_recovery.groupby(["dataset", "benchmark"], as_index=False)
        .agg(
            mean_exact_recovery=("exact_recovery_to_control", "mean"),
            mean_jsd_to_control=("jsd_to_control_equilibrium", "mean"),
        )
        .sort_values(["dataset", "mean_exact_recovery", "mean_jsd_to_control"], ascending=[True, False, True])
        .groupby("dataset", as_index=False)
        .first()
    )
    strongest = dose_summary.sort_values("max_l1_equilibrium_shift", ascending=False).groupby("dataset", as_index=False).first()
    stable_summary = stability.groupby("dataset", as_index=False).agg(
        mean_exact_recovery=("exact_label_recovery_fraction", "mean"),
        mean_composition_jsd=("composition_jsd_to_control", "mean"),
    )
    hysteresis_summary = hysteresis.groupby(["dataset", "strategy"], as_index=False)["hysteresis_gap"].max().sort_values("hysteresis_gap", ascending=False)
    replicated = replication[replication["n_independent_datasets"] >= 2].sort_values(["source_group", "endpoint", "perturbed_strategy"])
    duplicate_groups = Counter(state.initial_hash for state in states)
    duplicate_names = [state.name for state in states if duplicate_groups[state.initial_hash] > 1]

    lines = [
        "# Virtual-Cell Strategy-Equilibrium Upgrade Report",
        "",
        "## Study Scope",
        "",
        f"The upgrade analysed {len(states)} executable spatial runs representing {len(independent)} non-technical runs. Each saved Real-ST terminal state was treated as a baseline equilibrium; spatial interactions were estimated locally at that equilibrium before counterfactual strategy, graph, and initial-state perturbations were applied.",
        "",
        f"Technical duplicate runs detected by exact initial-assignment hash: {', '.join(duplicate_names) if duplicate_names else 'none'}.",
        "",
        "## Strongest Strategy Control Per Dataset",
        "",
        markdown_table(strongest, ["dataset", "strategy", "max_l1_equilibrium_shift", "target_fraction_dynamic_range", "max_adjacent_fraction_jump", "largest_jump_midpoint_dose", "any_nonconvergence"]),
        "",
        "## Stability After Terminal Perturbation",
        "",
        markdown_table(stable_summary, ["dataset", "mean_exact_recovery", "mean_composition_jsd"]),
        "",
        "## Equilibrium Basins",
        "",
        markdown_table(basin_summary, ["dataset", "n_initial_conditions", "n_equilibrium_basins", "dominant_basin_fraction", "basin_entropy", "max_terminal_jsd_from_control"]),
        "",
        "## Strict Perturbed-Equilibrium Recovery Benchmark",
        "",
        markdown_table(best_benchmark, ["dataset", "benchmark", "mean_exact_recovery", "mean_jsd_to_control"]),
        "",
        "The benchmark perturbs 5% of equilibrium labels and compares recovery under the spatial empirical-game model against no-spatial, no-interaction, endpoint-static, randomised-edge, and permuted-strategy controls. It is a stability and falsification benchmark, not a claim that this engine outperforms published tools on their native tasks.",
        "",
        "## Largest Path-Dependence Signals",
        "",
        markdown_table(hysteresis_summary, ["dataset", "strategy", "hysteresis_gap"], max_rows=20),
        "",
        "## Cross-Cohort Replication",
        "",
        "Direction concordance below is evaluated on macro-ecological endpoints, not on the tautological increase of a strategy under its own positive bias.",
        "",
        markdown_table(replicated.sort_values("median_dynamic_range", ascending=False), ["source_group", "endpoint", "perturbed_strategy", "n_independent_datasets", "direction_concordance", "median_dose_response_rho", "median_dynamic_range", "datasets"], max_rows=30),
        "",
        "## Cross-Cohort Strategy-Sensitivity Rank Concordance",
        "",
        markdown_table(rank_replication, ["source_group", "endpoint", "dataset_left", "dataset_right", "strategy_sensitivity_rank_rho", "rank_p_value", "left_top_strategy", "right_top_strategy", "top_strategy_match"]),
        "",
        "## Interpretation Boundary",
        "",
        "These experiments establish data-anchored virtual ecological agents and quantify strategy-dependent equilibrium sensitivity, stability, basin structure, dose response, and replication. They do not make the agents full molecular digital twins, and they do not validate clinical treatment efficacy. A higher-tier claim still requires prospective perturbation, pre/post-treatment spatial data, or outcome-linked validation.",
        "",
    ]
    (out_dir / "VIRTUAL_CELL_EQUILIBRIUM_UPGRADE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = Path(args.project_root).resolve()
    config = load_config(Path(args.config).resolve())
    entries = config["datasets"][: args.max_datasets] if args.max_datasets else config["datasets"]
    out_dir = Path(args.output_dir).resolve()
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    states = [state_from_config(root, entry) for entry in entries]
    benchmark_rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    dose_rows: list[dict] = []
    path_rows: list[dict] = []
    stability_rows: list[dict] = []
    basin_rows: list[dict] = []
    basin_summaries: list[dict] = []

    for index, state in enumerate(states, start=1):
        print(f"[{index}/{len(states)}] {state.name}: n={len(state.initial_labels)} strategies={len(state.strategies)}")
        benchmark, sensitivity = benchmark_dataset(state, config)
        benchmark_rows.extend(benchmark)
        sensitivity_rows.extend(sensitivity)
        dose, paths = independent_dose_scan(state, config)
        dose_rows.extend(dose)
        path_rows.extend(paths)
        stability, basins, basin_summary = stability_and_basins(state, config)
        stability_rows.extend(stability)
        basin_rows.extend(basins)
        basin_summaries.append(basin_summary)

    benchmark_df = pd.DataFrame(benchmark_rows)
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    dose_df = pd.DataFrame(dose_rows)
    path_df = pd.DataFrame(path_rows)
    stability_df = pd.DataFrame(stability_rows)
    basin_df = pd.DataFrame(basin_rows)
    basin_summary_df = pd.DataFrame(basin_summaries)
    dose_summary_df = summarize_dose_response(dose_df)
    endpoint_summary_df = summarize_ecological_endpoints(dose_df)
    hysteresis_df = summarize_hysteresis(path_df)
    replication_df = cross_cohort_replication(endpoint_summary_df, states)
    rank_replication_df = cross_cohort_strategy_rank_concordance(endpoint_summary_df, states)

    outputs = {
        "benchmark_equilibrium_recovery.csv": benchmark_df,
        "neighborhood_k_sensitivity.csv": sensitivity_df,
        "strategy_dose_response.csv": dose_df,
        "strategy_dose_response_summary.csv": dose_summary_df,
        "ecological_endpoint_response_summary.csv": endpoint_summary_df,
        "dose_path_trajectories.csv": path_df,
        "dose_hysteresis_summary.csv": hysteresis_df,
        "equilibrium_stability.csv": stability_df,
        "equilibrium_basin_runs.csv": basin_df,
        "equilibrium_basin_summary.csv": basin_summary_df,
        "cross_cohort_endpoint_replication.csv": replication_df,
        "cross_cohort_strategy_rank_concordance.csv": rank_replication_df,
    }
    for filename, frame in outputs.items():
        frame.to_csv(table_dir / filename, index=False)

    metadata = pd.DataFrame(
        [
            {
                "dataset": state.name,
                "n_agents": len(state.initial_labels),
                "n_strategies": len(state.strategies),
                "strategies": ";".join(state.strategies),
                "source_group": state.source_group,
                "replication_type": state.replication_type,
                "initial_assignment_sha256": state.initial_hash,
            }
            for state in states
        ]
    )
    metadata.to_csv(table_dir / "dataset_registry.csv", index=False)
    save_figures(out_dir, dose_summary_df, benchmark_df, stability_df, basin_summary_df, replication_df, rank_replication_df)
    write_report(out_dir, states, dose_summary_df, hysteresis_df, benchmark_df, stability_df, basin_summary_df, replication_df, rank_replication_df)
    print(f"Wrote equilibrium upgrade outputs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
