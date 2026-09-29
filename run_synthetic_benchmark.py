#!/usr/bin/env python
"""Run planted-equilibrium recovery benchmarks across synthetic spatial ecologies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from src.equilibrium_engine import (  # noqa: E402
    DatasetState,
    EmpiricalSpatialEquilibriumModel,
    jensen_shannon_distance,
    strategy_fractions,
)


STRATEGIES = ("attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(HERE / "outputs" / "synthetic_benchmark"))
    return parser.parse_args()


def grid_coordinates(size: int = 30) -> np.ndarray:
    return np.array([[x, y] for y in range(size) for x in range(size)], dtype=float)


def planted_labels(layout: str, size: int = 30) -> np.ndarray:
    coordinates = grid_coordinates(size)
    x = coordinates[:, 0]
    y = coordinates[:, 1]
    center_distance = np.sqrt((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2)
    labels = np.full(len(coordinates), 3, dtype=np.int16)
    if layout == "core_periphery":
        labels[center_distance < size * 0.20] = 4
        labels[(center_distance >= size * 0.20) & (center_distance < size * 0.34)] = 6
        labels[center_distance >= size * 0.34] = 0
    elif layout == "stripes":
        stripe = (x // 5).astype(int) % 4
        mapping = np.array([4, 6, 0, 5], dtype=np.int16)
        labels = mapping[stripe]
    elif layout == "patches":
        labels[(x < size / 2) & (y < size / 2)] = 4
        labels[(x >= size / 2) & (y < size / 2)] = 0
        labels[(x < size / 2) & (y >= size / 2)] = 6
        labels[(x >= size / 2) & (y >= size / 2)] = 5
        labels[(np.abs(x - y) <= 1)] = 1
    elif layout == "mixed_ecology":
        labels = ((x // 6 + 2 * (y // 6)) % len(STRATEGIES)).astype(np.int16)
        labels[center_distance < size * 0.15] = 4
        labels[(center_distance >= size * 0.15) & (center_distance < size * 0.24)] = 7
    else:
        raise ValueError(layout)
    return labels


def add_boundary_noise(labels: np.ndarray, noise_fraction: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = labels.copy()
    count = int(round(len(labels) * noise_fraction))
    if count:
        indices = rng.choice(len(labels), size=count, replace=False)
        offsets = rng.integers(1, len(STRATEGIES), size=count)
        noisy[indices] = (noisy[indices] + offsets) % len(STRATEGIES)
    return noisy


def majority_vote(initial: np.ndarray, neighbors: np.ndarray, rounds: int = 20) -> np.ndarray:
    labels = initial.copy()
    for _ in range(rounds):
        neighbor_labels = labels[neighbors]
        counts = np.stack([(neighbor_labels == idx).sum(axis=1) for idx in range(len(STRATEGIES))], axis=1)
        counts[np.arange(len(labels)), labels] += 1
        updated = np.argmax(counts, axis=1).astype(np.int16)
        if np.array_equal(updated, labels):
            break
        labels = updated
    return labels


def main() -> int:
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    layouts = ["core_periphery", "stripes", "patches", "mixed_ecology"]
    equilibrium_noise_levels = [0.0, 0.05, 0.10]
    perturbation_levels = [0.05, 0.10, 0.20, 0.30]
    seeds = [13, 29, 47, 61, 83]
    coordinates = grid_coordinates()

    for layout in layouts:
        planted = planted_labels(layout)
        for equilibrium_noise in equilibrium_noise_levels:
            equilibrium = add_boundary_noise(planted, equilibrium_noise, 2026)
            state = DatasetState(
                name=f"{layout}_noise{equilibrium_noise:.2f}",
                coordinates=coordinates,
                spot_ids=tuple(f"s{idx}" for idx in range(len(coordinates))),
                initial_labels=equilibrium,
                observed_final_labels=equilibrium,
                strategies=STRATEGIES,
                source_group="synthetic",
                replication_type="planted_equilibrium",
                initial_hash=f"{layout}_{equilibrium_noise}",
            )
            model = EmpiricalSpatialEquilibriumModel(state, k=6, memory_weight=0.6, interaction_weight=0.5)
            reference = model.simulate(max_rounds=40)
            reference_fractions = strategy_fractions(reference.labels, len(STRATEGIES))
            for perturbation in perturbation_levels:
                for seed in seeds:
                    perturbed = model.perturb_labels(reference.labels, perturbation, seed)
                    methods: dict[str, np.ndarray] = {
                        "spatial_game": model.simulate(initial_labels=perturbed, max_rounds=40).labels,
                        "no_spatial": model.simulate(initial_labels=perturbed, max_rounds=40, mode="no_spatial").labels,
                        "static": perturbed,
                        "random_edges": model.simulate(initial_labels=perturbed, max_rounds=40, mode="random_edges", random_seed=seed).labels,
                        "majority_vote": majority_vote(perturbed, model.neighbors),
                    }
                    for method, recovered in methods.items():
                        fractions = strategy_fractions(recovered, len(STRATEGIES))
                        rows.append(
                            {
                                "layout": layout,
                                "equilibrium_noise": equilibrium_noise,
                                "perturbation_fraction": perturbation,
                                "seed": seed,
                                "method": method,
                                "exact_recovery_fraction": float(np.mean(recovered == reference.labels)),
                                "composition_jsd": jensen_shannon_distance(fractions, reference_fractions),
                            }
                        )

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "synthetic_equilibrium_recovery.csv", index=False)
    summary = frame.groupby(["method", "perturbation_fraction"], as_index=False).agg(
        mean_exact_recovery=("exact_recovery_fraction", "mean"),
        sd_exact_recovery=("exact_recovery_fraction", "std"),
        mean_composition_jsd=("composition_jsd", "mean"),
        n_scenarios=("exact_recovery_fraction", "size"),
    )
    summary.to_csv(out_dir / "synthetic_equilibrium_recovery_summary.csv", index=False)

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for method, group in summary.groupby("method"):
        group = group.sort_values("perturbation_fraction")
        ax.errorbar(
            group["perturbation_fraction"],
            group["mean_exact_recovery"],
            yerr=group["sd_exact_recovery"],
            marker="o",
            capsize=3,
            label=method,
        )
    ax.set_xlabel("Initial label perturbation fraction")
    ax.set_ylabel("Exact recovery to planted equilibrium")
    ax.set_ylim(0, 1.02)
    ax.set_title("Planted-equilibrium recovery across 12 spatial ecologies")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "figure4_synthetic_equilibrium_recovery.png", dpi=300)
    fig.savefig(out_dir / "figure4_synthetic_equilibrium_recovery.pdf")
    plt.close(fig)

    best = summary.sort_values(["perturbation_fraction", "mean_exact_recovery"], ascending=[True, False]).groupby("perturbation_fraction", as_index=False).first()
    lines = [
        "# Synthetic Planted-Equilibrium Benchmark",
        "",
        "The benchmark spans four spatial layouts and three equilibrium-noise levels (12 planted ecologies), with four initial perturbation levels and five random seeds. It evaluates recovery to known equilibrium labels and does not constitute biological validation.",
        "",
        "| Perturbation | Best method | Mean exact recovery | Mean composition JSD |",
        "| --- | --- | --- | --- |",
    ]
    for row in best.to_dict("records"):
        lines.append(
            f"| {row['perturbation_fraction']:.2f} | {row['method']} | {row['mean_exact_recovery']:.4f} | {row['mean_composition_jsd']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Interpretation boundary: planted recovery tests software behaviour, spatial denoising, and equilibrium restoration under controlled truth. It cannot establish clinical or cross-cancer biological validity.",
            "",
        ]
    )
    (out_dir / "SYNTHETIC_EQUILIBRIUM_BENCHMARK.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"synthetic_benchmark rows={len(frame)} scenarios=12")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

