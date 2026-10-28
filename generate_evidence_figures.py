#!/usr/bin/env python
"""Generate spatial, method-flow and equilibrium-transition evidence figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

import figure_style as fs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
DISPLAY = {"breast_visium": "Breast A1", "breast_visium_a2": "Breast A2", "prostate_h5ad": "Prostate",
           "colorectal_h5ad": "CRC HD", "colon_visium_hd_fresh_frozen_public": "Independent colon HD"}
TECHNICAL = {"colorectal_visium_hd_public"}
STRATEGIES = ["attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress"]
STRATEGY_COLORS = {"attack": "#D55E00", "dormant": "#CC79A7", "invade": "#E69F00", "neutral": "#999999",
                   "proliferate": "#0072B2", "resist": "#009E73", "support": "#56B4E9", "suppress": "#F0E442"}
# The width each figure actually exports at, measured from the shipped PDF MediaBox.
# figure_style turns that into the size uplift that keeps the smallest text above the
# journal floor once the figure is typeset at 190 mm, and save() refuses a figure that
# comes out wider than this.
WIDTH_MM = {"figure5_spatial_organization": 242.6, "figure6_method_flow": 224.8,
            "figure7_equilibrium_state_transitions": 216.3}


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
    fs.apply(WIDTH_MM["figure5_spatial_organization"])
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
        ax.set_title(DISPLAY[entry["name"]])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(x.min() - 0.02 * scale, x.max() + 0.02 * scale)
        ax.set_ylim(y.min() - 0.02 * scale, y.max() + 0.02 * scale)
        ax.invert_yaxis()
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.015), frameon=False,
               title="Terminal strategy")
    for ax, letter in zip(axes[:5], "abcde"):
        fs.panel(ax, letter)
    fig.suptitle("Observed spatial organisation of terminal ecological strategies", y=0.995,
                 fontsize=fs.size("suptitle"), fontweight="semibold")
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    fs.save(fig, FIG, "figure5_spatial_organization")

    rows = []
    for entry in entries:
        data, _ = load_terminal(entry)
        rows.append(data.assign(dataset=entry["name"]))
    pd.concat(rows, ignore_index=True).to_csv(OUT / "tables" / "figure5_spatial_organization_source.csv", index=False)


FLOW_EDGE = "#3B4A54"
# One fill per stage class, keyed to the colour strip under the boxes so the reader
# can tell what kind of step each box is without re-reading its text.
FLOW_CLASS = {"input": "#E8F1F5", "model": "#DDEFE4", "probe": "#FFF2CC", "evidence": "#FCE4D6"}
FLOW_ROW1 = [
    ("Public spatial input", "coordinates + terminal strategy", "input"),
    ("Spatial graph", "k-nearest neighbours (k = 6)", "model"),
    ("Empirical interaction matrix", "log-enrichment + Laplace smoothing", "model"),
    ("Synchronous update", "memory 0.6, interaction 0.5,\nmax 40 rounds", "model"),
]
FLOW_PROBES = [
    ("Strategy-bias traversal", "8 strategies × 9 bias levels", "probe"),
    ("Initial-state perturbation", "5% stability test; 36 basin starts", "probe"),
]
FLOW_EVIDENCE = ("Equilibrium evidence",
                 "recovery to control, hysteresis, basin topology,\nlocal stability, structural nulls and cross-input replication",
                 "evidence")
# Box grid in axes fraction. Four equal columns span x = 0.02 .. 0.969, and the
# evidence box shares the last column's right edge so the connector from the update
# step drops straight into it instead of elbowing across the figure.
FLOW_W, FLOW_H, FLOW_GAP = 0.205, 0.175, 0.043
FLOW_X = [0.02 + i * (FLOW_W + FLOW_GAP) for i in range(4)]
FLOW_R1_Y = 0.655
FLOW_PROBE_X, FLOW_PROBE_W = 0.02, 0.30
FLOW_EV_X = FLOW_PROBE_X + FLOW_PROBE_W + 0.13
FLOW_EV_W = FLOW_X[-1] + FLOW_W - FLOW_EV_X
FLOW_EV_Y1 = 0.335 + FLOW_H
FLOW_KEY_W, FLOW_KEY_H, FLOW_KEY_Y = 0.013, 0.030, 0.058
# One line of note-size text as a fraction of this figure's 4.08 inch axes height.
FLOW_LINE_AXES = 0.031


def _flow_box(ax, x0: float, y0: float, w: float, h: float, heading: str, detail: str, kind: str) -> None:
    """One rounded stage box with a semibold heading above its detail lines.

    The two text anchors are placed a line apart around the box centre rather than at
    fixed offsets, so a one-line and a three-line label both sit as a block.
    """
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.0,rounding_size=0.012",
                                linewidth=0.9, edgecolor=FLOW_EDGE, facecolor=FLOW_CLASS[kind],
                                mutation_aspect=0.45))
    line = FLOW_LINE_AXES
    lines = detail.count("\n") + 1
    ax.text(x0 + w / 2, y0 + h / 2 + line * lines / 2, heading, ha="center", va="center",
            fontsize=fs.size("title"), fontweight="semibold", color=FLOW_EDGE)
    ax.text(x0 + w / 2, y0 + h / 2 - line / 2, detail, ha="center", va="center", fontsize=fs.size("note"))


def _flow_arrow(ax, start, end) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.0,
                                 color=FLOW_EDGE, shrinkA=0, shrinkB=0, zorder=4))


def _assert_flow_text_fits(ax, boxes) -> None:
    """Refuse a flow figure whose labels have outgrown their boxes.

    The box grid is fixed in axes fraction, so the only thing that can break it is
    text: a longer label or a wider uplift from a re-measured export width.
    """
    renderer = ax.figure.canvas.get_renderer()
    for (x0, y0, w, h), texts in boxes:
        box = ax.transAxes.transform([(x0, y0), (x0 + w, y0 + h)])
        limit = abs(box[1][0] - box[0][0]) - 6.0
        for text in texts:
            span = text.get_window_extent(renderer)
            if span.width > limit:
                raise ValueError(f"flow label overflows its box by {span.width - limit:.1f} pt: "
                                 f"{text.get_text()[:38]!r}")


def method_flow() -> None:
    fs.apply(WIDTH_MM["figure6_method_flow"])
    fig, ax = plt.subplots(figsize=(11, 5.3))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    measured: list[tuple[tuple[float, float, float, float], list]] = []

    def add(x0, y0, w, h, heading, detail, kind):
        _flow_box(ax, x0, y0, w, h, heading, detail, kind)
        measured.append(((x0, y0, w, h),
                         [t for t in ax.texts if t.get_text() in (heading, detail)]))

    ax.text(FLOW_X[0], 0.865, "Model construction", fontsize=fs.size("note"),
            fontweight="semibold", color=FLOW_EDGE)
    for (heading, detail, kind), x0 in zip(FLOW_ROW1, FLOW_X):
        add(x0, FLOW_R1_Y, FLOW_W, FLOW_H, heading, detail, kind)
    for x0, x1 in zip(FLOW_X[:-1], FLOW_X[1:]):
        _flow_arrow(ax, (x0 + FLOW_W + 0.004, FLOW_R1_Y + FLOW_H / 2),
                    (x1 - 0.004, FLOW_R1_Y + FLOW_H / 2))

    ax.text(FLOW_X[0], 0.575, "Counterfactual probes", fontsize=fs.size("note"),
            fontweight="semibold", color=FLOW_EDGE)
    probe_y = [0.335, 0.135]
    for (heading, detail, kind), y0 in zip(FLOW_PROBES, probe_y):
        add(FLOW_PROBE_X, y0, FLOW_PROBE_W, FLOW_H, heading, detail, kind)
    add(FLOW_EV_X, probe_y[1], FLOW_EV_W, probe_y[0] + FLOW_H - probe_y[1], *FLOW_EVIDENCE)
    for y0 in probe_y:
        _flow_arrow(ax, (FLOW_PROBE_X + FLOW_PROBE_W + 0.004, y0 + FLOW_H / 2),
                    (FLOW_EV_X - 0.004, y0 + FLOW_H / 2))
    # Straight down from the update step into the evidence box: the probes are runs of
    # that same model, so the engine feeds the read-out directly.
    _flow_arrow(ax, (FLOW_X[-1] + FLOW_W / 2, FLOW_R1_Y), (FLOW_X[-1] + FLOW_W / 2, FLOW_EV_Y1 + 0.004))

    for i, (kind, label) in enumerate([("input", "observed input"), ("model", "model construction"),
                                       ("probe", "counterfactual probe"), ("evidence", "equilibrium read-out")]):
        x0 = FLOW_X[i]
        ax.add_patch(Rectangle((x0, FLOW_KEY_Y - FLOW_KEY_H / 2), FLOW_KEY_W, FLOW_KEY_H,
                               facecolor=FLOW_CLASS[kind], edgecolor=FLOW_EDGE, linewidth=0.6))
        ax.text(x0 + FLOW_KEY_W + 0.008, FLOW_KEY_Y, label, ha="left", va="center",
                fontsize=fs.size("note"))
    ax.text(0.5, -0.012, "All outputs are computational equilibrium hypotheses; agents are spatial "
            "ecological units, not molecular digital twins.", transform=ax.transAxes,
            ha="center", va="top", fontsize=fs.size("note"), style="italic", color="#555555")
    fs.panel(ax, "a")
    ax.set_title("Auditable method flow")
    fig.canvas.draw()
    _assert_flow_text_fits(ax, measured)
    fs.save(fig, FIG, "figure6_method_flow")
    pd.DataFrame([
        ["coordinates + terminal strategy", "observed input"], ["k-nearest neighbours", "k=6"],
        ["interaction estimation", "log enrichment, Laplace smoothing, row centring, clipping"],
        ["update", "memory 0.6; interaction 0.5; max 40 rounds"],
        ["dose", "8 strategies; bias -0.60 to +0.60 at 9 levels"],
        ["stability/basins", "5% perturbation; 5 seeds; 36 initial conditions"],
    ], columns=["step", "implemented evidence"]).to_csv(OUT / "tables" / "figure6_method_flow_source.csv", index=False)


def equilibrium_transitions() -> None:
    fs.apply(WIDTH_MM["figure7_equilibrium_state_transitions"])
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
    ax[0].set_xlabel("Support bias"); ax[0].set_ylabel("Terminal support fraction"); ax[0].legend(frameon=False)
    colors = {0: "#0072B2", 1: "#D55E00", 2: "#009E73", 3: "#CC79A7"}
    for bid, part in basin.groupby("basin_id"):
        ax[1].scatter(part.initial_perturbation_fraction, part.composition_jsd_to_observed_initial_control,
                       s=38, color=colors.get(int(bid), "#555555"), label=f"Basin {int(bid)+1}")
    ax[1].set_title("Initial-state basins: Breast A1")
    ax[1].set_xlabel("Initial label perturbation fraction"); ax[1].set_ylabel("Terminal composition JSD"); ax[1].legend(frameon=False)
    for dataset, strategy, name in chosen:
        part = response[(response.dataset == dataset) & (response.strategy == strategy)].sort_values("dose")
        ax[2].plot(part.dose, part.target_fraction, marker="o", linewidth=1.8, markersize=4, label=f"{name}: {strategy}")
    ax[2].set_title("Dataset-specific equilibrium transitions")
    ax[2].set_xlabel("Strategy bias"); ax[2].set_ylabel("Terminal target fraction"); ax[2].legend(frameon=False)
    for a, letter in zip(ax, "abc"):
        fs.panel(a, letter)
    fs.save(fig, FIG, "figure7_equilibrium_state_transitions")
    path.to_csv(OUT / "tables" / "figure7_breast_support_path_source.csv", index=False)
    basin.to_csv(OUT / "tables" / "figure7_breast_basin_source.csv", index=False)
    response[response.apply(lambda r: (r.dataset, r.strategy) in {(x[0], x[1]) for x in chosen}, axis=1)].to_csv(
        OUT / "tables" / "figure7_cross_dataset_transition_source.csv", index=False)


if __name__ == "__main__":
    spatial_organization(); method_flow(); equilibrium_transitions()
    print("evidence figures written to", FIG)
