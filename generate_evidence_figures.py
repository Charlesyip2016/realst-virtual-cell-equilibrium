#!/usr/bin/env python
"""Generate spatial, method-flow and equilibrium-transition evidence figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


HERE = Path(__file__).resolve().parent
ROOT = HERE
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
DISPLAY = {"breast_visium": "Breast A1", "breast_visium_a2": "Breast A2", "prostate_h5ad": "Prostate",
           "colorectal_h5ad": "CRC HD", "colon_visium_hd_fresh_frozen_public": "Colon HD FF"}
TECHNICAL = {"colorectal_visium_hd_public"}
STRATEGIES = ["attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress"]
STRATEGY_COLORS = {"attack": "#D55E00", "dormant": "#CC79A7", "invade": "#E69F00", "neutral": "#999999",
                   "proliferate": "#0072B2", "resist": "#009E73", "support": "#56B4E9", "suppress": "#F0E442"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 11, "pdf.fonttype": 42, "ps.fonttype": 42})


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def dataset_paths() -> list[dict]:
    config = json.loads((HERE / "config" / "datasets.json").read_text(encoding="utf-8"))
    return [d for d in config["datasets"] if d["name"] not in TECHNICAL]


def load_terminal(entry: dict) -> tuple[pd.DataFrame, pd.Series]:
    coordinates = pd.read_csv(ROOT / entry["coordinates"])
    id_column = coordinates.columns[0]
    coordinates = coordinates.rename(columns={id_column: "agent_id"})
    history = json.loads((ROOT / entry["history"]).read_text(encoding="utf-8"))
    labels = pd.Series(history[-1]["assignments"], name="strategy").rename_axis("agent_id").reset_index()
    merged = coordinates.merge(labels, on="agent_id", how="inner")
    return merged, merged["strategy"]


def spatial_organization() -> None:
    entries = dataset_paths()
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), constrained_layout=False)
    axes = axes.ravel()
    for ax, entry in zip(axes, entries):
        data, _ = load_terminal(entry)
        x, y = data["x"].to_numpy(), data["y"].to_numpy()
        scale = max(np.ptp(x), np.ptp(y))
        for strategy in STRATEGIES:
            part = data[data.strategy == strategy]
            ax.scatter(part.x, part.y, s=max(1.5, 12_000 / len(data)), c=STRATEGY_COLORS[strategy],
                       label=strategy, linewidths=0, alpha=0.82, rasterized=True)
        ax.set_title(DISPLAY[entry["name"]], loc="left", fontweight="bold")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(x.min() - 0.02 * scale, x.max() + 0.02 * scale)
        ax.set_ylim(y.min() - 0.02 * scale, y.max() + 0.02 * scale)
        ax.invert_yaxis()
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False,
               title="Terminal strategy")
    for ax, letter in zip(axes[:5], "abcde"):
        ax.text(-0.08, 1.04, letter, transform=ax.transAxes, fontsize=14, fontweight="bold")
    fig.suptitle("Observed spatial organisation of terminal ecological strategies", y=0.995, fontsize=14)
    fig.tight_layout(rect=[0, 0.12, 1, 0.96])
    save(fig, "figure5_spatial_organization")

    rows = []
    for entry in entries:
        data, _ = load_terminal(entry)
        rows.append(data.assign(dataset=entry["name"]))
    pd.concat(rows, ignore_index=True).to_csv(OUT / "tables" / "figure5_spatial_organization_source.csv", index=False)


def method_flow() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    boxes = [
        (0.03, 0.56, 0.17, 0.22, "Public spatial input\ncoordinates + terminal strategy", "#E8F1F5"),
        (0.27, 0.56, 0.17, 0.22, "Spatial graph\nk-nearest neighbours (k=6)", "#E8F1F5"),
        (0.51, 0.56, 0.17, 0.22, "Empirical interaction\nlog-enrichment + smoothing", "#E8F1F5"),
        (0.75, 0.56, 0.20, 0.22, "Synchronous update\nmemory 0.6 + interaction 0.5\n+ strategy bias", "#DDEFE4"),
        (0.27, 0.16, 0.17, 0.22, "Dose traversal\n8 strategies × 9 bias levels", "#FFF2CC"),
        (0.51, 0.16, 0.17, 0.22, "Initial-state perturbation\n5% stability; 36 basin starts", "#FFF2CC"),
        (0.75, 0.16, 0.20, 0.22, "Equilibrium evidence\nrecovery, basins, hysteresis,\nreplication and nulls", "#FCE4D6"),
    ]
    for x, y, w, h, text, color in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                               linewidth=1.2, edgecolor="#3B4A54", facecolor=color)
        ax.add_patch(patch); ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)
    arrows = [((0.20, .67), (.27, .67)), ((.44, .67), (.51, .67)), ((.68, .67), (.75, .67)),
              ((.835, .56), (.835, .38)), ((.35, .56), (.35, .38)), ((.59, .56), (.59, .38)),
              ((.44, .27), (.75, .27)), ((.68, .27), (.75, .27))]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#3B4A54"))
    ax.text(.03, .90, "Data anchoring", fontsize=10, fontweight="bold", color="#3B4A54")
    ax.text(.27, .90, "Counterfactual dynamics", fontsize=10, fontweight="bold", color="#3B4A54")
    ax.text(.27, .08, "All outputs are computational equilibrium hypotheses; agents are spatial ecological units, not molecular digital twins.", fontsize=8)
    ax.text(.005, .94, "a", fontsize=14, fontweight="bold")
    save(fig, "figure6_method_flow")
    pd.DataFrame([
        ["coordinates + terminal strategy", "observed input"], ["k-nearest neighbours", "k=6"],
        ["interaction estimation", "log enrichment, Laplace smoothing, row centring, clipping"],
        ["update", "memory 0.6; interaction 0.5; max 40 rounds"],
        ["dose", "8 strategies; bias -0.60 to +0.60 at 9 levels"],
        ["stability/basins", "5% perturbation; 5 seeds; 36 initial conditions"],
    ], columns=["step", "implemented evidence"]).to_csv(OUT / "tables" / "figure6_method_flow_source.csv", index=False)


def equilibrium_transitions() -> None:
    path = pd.read_csv(OUT / "tables" / "dose_path_trajectories.csv")
    path = path[(path.dataset == "breast_visium") & (path.strategy == "support")]
    basin = pd.read_csv(OUT / "tables" / "equilibrium_basin_runs.csv")
    basin = basin[basin.dataset == "breast_visium"]
    response = pd.read_csv(OUT / "tables" / "strategy_dose_response.csv")
    chosen = [("breast_visium", "support", "Breast A1"), ("colorectal_h5ad", "resist", "CRC HD"), ("prostate_h5ad", "invade", "Prostate")]
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 3.4), constrained_layout=True)
    for direction, part in path.groupby("path_direction"):
        part = part.sort_values("dose")
        ax[0].plot(part.dose, part.target_fraction, marker="o", linewidth=1.8, markersize=4, label=direction.title())
    ax[0].set_title("Path dependence: Breast A1")
    ax[0].set_xlabel("Support bias"); ax[0].set_ylabel("Terminal support fraction"); ax[0].legend(frameon=False, fontsize=8)
    colors = {0: "#0072B2", 1: "#D55E00", 2: "#009E73", 3: "#CC79A7"}
    for bid, part in basin.groupby("basin_id"):
        ax[1].scatter(part.initial_perturbation_fraction, part.composition_jsd_to_observed_initial_control,
                       s=38, color=colors.get(int(bid), "#555555"), label=f"Basin {int(bid)+1}")
    ax[1].set_title("Initial-state basins: Breast A1")
    ax[1].set_xlabel("Initial label perturbation fraction"); ax[1].set_ylabel("Terminal composition JSD"); ax[1].legend(frameon=False, fontsize=7)
    for dataset, strategy, name in chosen:
        part = response[(response.dataset == dataset) & (response.strategy == strategy)].sort_values("dose")
        ax[2].plot(part.dose, part.target_fraction, marker="o", linewidth=1.8, markersize=4, label=f"{name}: {strategy}")
    ax[2].set_title("Dataset-specific equilibrium transitions")
    ax[2].set_xlabel("Strategy bias"); ax[2].set_ylabel("Terminal target fraction"); ax[2].legend(frameon=False, fontsize=7)
    for a, letter in zip(ax, "abc"): a.text(-0.12, 1.08, letter, transform=a.transAxes, fontsize=14, fontweight="bold")
    save(fig, "figure7_equilibrium_state_transitions")
    path.to_csv(OUT / "tables" / "figure7_breast_support_path_source.csv", index=False)
    basin.to_csv(OUT / "tables" / "figure7_breast_basin_source.csv", index=False)
    response[response.apply(lambda r: (r.dataset, r.strategy) in {(x[0], x[1]) for x in chosen}, axis=1)].to_csv(
        OUT / "tables" / "figure7_cross_dataset_transition_source.csv", index=False)


if __name__ == "__main__":
    spatial_organization(); method_flow(); equilibrium_transitions()
    print("evidence figures written to", FIG)
