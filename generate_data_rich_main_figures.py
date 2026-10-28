#!/usr/bin/env python
"""Create data-dense, evidence-first Nature Communications main figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from generate_evidence_figures import DISPLAY, STRATEGIES, STRATEGY_COLORS, dataset_paths, load_terminal
import figure_style as fs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "outputs"
FIG = OUT / "data_rich_main_figures"
FIG.mkdir(exist_ok=True)
TABLE = OUT / "tables"
DATASET_ORDER = ["breast_visium", "breast_visium_a2", "prostate_h5ad", "colorectal_h5ad"]
DATASET_LABEL = {key: DISPLAY[key] for key in DATASET_ORDER}
METHOD_LABEL = {
    "spatial_recovery": "Spatial game", "static_recovery": "Static",
    "no_spatial_recovery": "No spatial", "no_interaction_recovery": "No interaction",
    "random_edges_recovery": "Random edges", "permuted_strategy_labels_recovery": "Permuted labels",
}
METHOD_COLOR = {"Spatial game": "#0072B2", "Static": "#999999", "No spatial": "#E69F00",
                "No interaction": "#CC79A7", "Random edges": "#D55E00", "Permuted labels": "#56B4E9"}
# Okabe-Ito, held constant across every panel that colours by dataset so the same
# tissue never changes meaning between panels.
DATASET_COLOR = {"breast_visium": "#0072B2", "breast_visium_a2": "#009E73",
                 "prostate_h5ad": "#D55E00", "colorectal_h5ad": "#CC79A7",
                 "Breast A1": "#0072B2", "Breast A2": "#009E73",
                 "Prostate": "#D55E00", "CRC HD": "#CC79A7"}
# The width each figure actually exports at, measured from the shipped PDF MediaBox.
# figure_style uses it to decide how much to inflate the size ladder so the smallest
# text still clears the journal floor once the columns are typeset at 190 mm, and
# save() refuses any figure that comes out wider than this.
WIDTH_MM = {"figure1": 182.1, "figure2": 185.8, "figure3": 185.8, "figure4": 187.0}


def label_color(value: float, cmap_name: str, vmin: float, vmax: float) -> str:
    """Pick black or white from the actual cell luminance instead of a magic threshold."""
    if not np.isfinite(value):
        return "black"
    span = (vmax - vmin) or 1.0
    rgb = np.asarray(plt.get_cmap(cmap_name)(np.clip((value - vmin) / span, 0, 1)))[:3]
    return "white" if float(np.dot(rgb, [0.299, 0.587, 0.114])) < 0.62 else "black"


def scale_bar_um(name: str) -> float:
    """Microns per coordinate unit, from the vendor scalefactors of the source Visium lane."""
    entry = next(d for d in dataset_paths() if d["name"] == name)
    # coordinates live at <platform>/<dataset>/inputs/..., so the vendor spatial
    # folder is two levels up from the inputs directory.
    parts = Path(entry["coordinates"]).parts
    spatial = ROOT.joinpath(*parts[:2]) / "raw" / "spatial" / "scalefactors_json.json"
    if not spatial.exists():
        raise FileNotFoundError(spatial)
    factors = json.loads(spatial.read_text(encoding="utf-8"))
    return 55.0 / float(factors["spot_diameter_fullres"])


def dose_heatmap(ax, summary: pd.DataFrame) -> None:
    pivot = summary[summary.dataset.isin(DATASET_ORDER)].pivot(index="strategy", columns="dataset", values="target_fraction_dynamic_range")
    pivot = pivot.reindex(index=STRATEGIES, columns=DATASET_ORDER)
    vmax = float(np.nanmax(pivot.to_numpy()))
    im = ax.imshow(pivot.to_numpy(), cmap="viridis", aspect="auto", vmin=0, vmax=vmax)
    ax.set_xticks(range(len(DATASET_ORDER)), [DATASET_LABEL[x] for x in DATASET_ORDER], rotation=30, ha="right")
    ax.set_yticks(range(len(STRATEGIES)), [x.capitalize() for x in STRATEGIES])
    ax.set_title("Dynamic range across dose traversal")
    for i in range(len(STRATEGIES)):
        for j in range(len(DATASET_ORDER)):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=fs.size("note"),
                    color=label_color(value, "viridis", 0, vmax))
    cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Terminal target-fraction range", fontsize=fs.size("axis"))


def figure1() -> None:
    fs.apply(WIDTH_MM["figure1"])
    summary = pd.read_csv(TABLE / "strategy_dose_response_summary.csv")
    trajectory = pd.read_csv(TABLE / "dose_path_trajectories.csv")
    basin = pd.read_csv(TABLE / "equilibrium_basin_runs.csv")
    response = pd.read_csv(TABLE / "strategy_dose_response.csv")
    fig = plt.figure(figsize=(7.2, 7.0), constrained_layout=False)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1, 1])
    ax_a, ax_b, ax_c, ax_d, ax_e = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, :])]
    data, _ = load_terminal(next(d for d in dataset_paths() if d["name"] == "breast_visium"))
    for strategy in STRATEGIES:
        part = data[data.strategy == strategy]
        ax_a.scatter(part.x, part.y, s=2.2, color=STRATEGY_COLORS[strategy], linewidths=0, rasterized=True, label=strategy.capitalize())
    ax_a.set_aspect("equal"); ax_a.invert_yaxis(); ax_a.set_xticks([]); ax_a.set_yticks([])
    ax_a.set_title("Breast A1 spatial units (n = 3,798)")
    # Coordinates are full-resolution image pixels; the vendor scalefactors give
    # 55 um spot diameter, which fixes the micron conversion for the scale bar.
    um_per_px = scale_bar_um("breast_visium")
    bar_um, bar_px = 1000.0, 1000.0 / um_per_px
    x_span = data.x.max() - data.x.min()
    y_span = data.y.max() - data.y.min()
    x0 = data.x.min() + 0.04 * x_span
    y0 = data.y.max() + 0.055 * y_span          # clear strip below the tissue
    ax_a.set_ylim(data.y.max() + 0.11 * y_span, data.y.min() - 0.02 * y_span)
    ax_a.plot([x0, x0 + bar_px], [y0, y0], color="black", lw=2.4, solid_capstyle="butt")
    ax_a.text(x0 + bar_px / 2, y0, " 1 mm  ", ha="center", va="center", fontsize=fs.size("note"),
              bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    handles, labels = ax_a.get_legend_handles_labels()
    ax_a.legend_.remove() if ax_a.legend_ else None
    fs.panel(ax_a, "a")
    dose_heatmap(ax_b, summary); fs.panel(ax_b, "b")
    part = trajectory[(trajectory.dataset == "breast_visium") & (trajectory.strategy == "support")]
    for direction, sub in part.groupby("path_direction"):
        sub = sub.sort_values("dose")
        ax_c.plot(sub.dose, sub.target_fraction, marker="o", lw=1.5, ms=3.5, label=direction.capitalize())
    ax_c.set(xlabel="Support bias", ylabel="Terminal support fraction", title="Path dependence: Breast A1")
    ax_c.legend(frameon=False, loc="upper left"); fs.panel(ax_c, "c")
    part = basin[basin.dataset == "breast_visium"]
    for bid, sub in part.groupby("basin_id"):
        ax_d.scatter(sub.initial_perturbation_fraction, sub.composition_jsd_to_observed_initial_control,
                     s=18, alpha=.85, label=f"Basin {int(bid) + 1}")
    ax_d.set(xlabel="Initial label perturbation", ylabel="Terminal composition JSD", title="Equilibrium basins: Breast A1")
    ax_d.legend(frameon=False, loc="upper left"); fs.panel(ax_d, "d")
    chosen = [("breast_visium", "support"), ("prostate_h5ad", "invade"), ("colorectal_h5ad", "resist")]
    for dataset, strategy in chosen:
        sub = response[(response.dataset == dataset) & (response.strategy == strategy)].sort_values("dose")
        ax_e.plot(sub.dose, sub.target_fraction, marker="o", ms=3.2, lw=1.6, color=STRATEGY_COLORS[strategy],
                  label=f"{DATASET_LABEL[dataset]}: {strategy}")
    ax_e.set(xlabel="Strategy bias", ylabel="Terminal target fraction", title="Representative strategy-specific equilibrium transitions")
    ax_e.legend(ncol=3, frameon=False, loc="upper left"); fs.panel(ax_e, "e")
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.012), frameon=False,
               title="Terminal strategy (panel a)", title_fontsize=fs.size("note"), markerscale=1.7, handletextpad=.3,
               columnspacing=.8)
    fig.tight_layout(rect=[0, .10, 1, 1])
    fs.save(fig, FIG, "figure1_observed_to_equilibrium")


def figure2() -> None:
    fs.apply(WIDTH_MM["figure2"])
    recovery = pd.read_csv(TABLE / "benchmark_equilibrium_recovery.csv")
    stability = pd.read_csv(TABLE / "equilibrium_stability.csv")
    basins = pd.read_csv(TABLE / "equilibrium_basin_summary.csv")
    inference = pd.read_csv(TABLE / "statistical_inference_summary.csv")
    fig = plt.figure(figsize=(7.2, 6.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    ax_a, ax_b, ax_c, ax_d = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    sub = recovery[recovery.benchmark.isin(METHOD_LABEL)].copy(); sub["label"] = sub.benchmark.map(METHOD_LABEL)
    # Static, no-spatial and no-interaction are the identity update here, so they
    # collapse to one arm and are placed last as a reference floor. The
    # spatial-dependence claim rests on random_edges and permuted labels, which
    # hold the interaction matrix fixed and vary only adjacency or identity.
    sub.loc[sub.label.isin({"Static", "No spatial", "No interaction"}), "label"] = "No-dynamics control (floor)"
    labels = ["Spatial game", "Random edges", "Permuted labels", "No-dynamics control (floor)"]
    arm_color = {"Spatial game": "#0072B2", "No-dynamics control (floor)": "#BBBBBB",
                 "Random edges": "#D55E00", "Permuted labels": "#56B4E9"}
    arm_alpha = {"Spatial game": .62, "Random edges": .62, "Permuted labels": .62,
                 "No-dynamics control (floor)": .35}
    rng = np.random.default_rng(7)
    for y, label in enumerate(labels):
        values = sub[sub.label == label].exact_recovery_to_control.dropna()
        ax_a.scatter(values, np.full(len(values), y) + rng.uniform(-.12, .12, len(values)), s=10,
                     alpha=arm_alpha[label], color=arm_color[label])
        if len(values): ax_a.plot([values.mean(), values.mean()], [y-.24, y+.24], color="black", lw=1.2)
    ax_a.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Exact recovery to control",
             title="Recovery collapses only when topology or identity is broken")
    # Read top-down, so the spatial game leads and the no-dynamics floor is shown
    # last, matching panel b and Table 2. The headroom keeps the top row clear of
    # the panel letter, which hangs above the axes edge.
    ax_a.set_ylim(len(labels) - .55, -.45)
    # Lower bound must clear the permuted-label arm (~0.19-0.22); the previous
    # 0.35 floor silently clipped the identity-null the panel title advertises.
    ax_a.set_xlim(.12, 1.01); ax_a.tick_params(axis="y", labelsize=fs.size("tick")); fs.panel(ax_a, "a")
    sub = inference[(inference.analysis == "real_equilibrium_recovery") & (inference.comparator.isin(METHOD_LABEL))].copy()
    sub["label"] = sub.comparator.map(METHOD_LABEL)
    # Collapse comparators whose test is numerically identical, matching Table 2.
    grouped: dict[tuple, pd.Series] = {}
    for _, row in sub.iterrows():
        grouped.setdefault((row.mean_paired_difference, row.bootstrap_ci_low,
                            row.bootstrap_ci_high, row.wilcoxon_p_value), row)
    rows = []
    for (_, lo, hi, _p), row in grouped.items():
        members = sub[(sub.mean_paired_difference == row.mean_paired_difference)
                      & (sub.wilcoxon_p_value == row.wilcoxon_p_value)].label.tolist()
        out = row.to_dict()
        out["label"] = (members[0] if len(members) == 1 else "no-dynamics control")
        rows.append(out)
    sub = pd.DataFrame(rows).sort_values("mean_paired_difference", ascending=False)
    sub["label"] = sub["label"].map({"static": "no-dynamics control", "no_spatial": "no-dynamics control",
                                     "no_interaction": "no-dynamics control"}).fillna(sub["label"])
    sub.loc[sub.label == "no-dynamics control", "label"] = "no-dynamics control (floor)"
    y = np.arange(len(sub))
    ax_b.errorbar(sub.mean_paired_difference, y,
                 xerr=[sub.mean_paired_difference-sub.bootstrap_ci_low, sub.bootstrap_ci_high-sub.mean_paired_difference],
                 fmt="o", color="#0072B2", capsize=2)
    ax_b.axvline(0, color="black", lw=.7)
    ax_b.set_xlim(-0.10, 0.84)
    ax_b.set(yticks=y, yticklabels=[f"vs {x}" for x in sub.label],
             xlabel="Spatial-game recovery advantage (95% CI)",
             title="Paired effect sizes, strongest evidence first")
    # Reversed bounds so row 0, the strongest evidence, is at the top: the panel title
    # and Table 2 both say "strongest first", which a reader takes to mean first from
    # the top. The headroom also clears the top label from the panel letter.
    ax_b.set_ylim(len(sub) - .55, -.45)
    ax_b.tick_params(axis="y", labelsize=fs.size("tick")); fs.panel(ax_b, "b")
    for i, dataset in enumerate(DATASET_ORDER):
        vals = stability[stability.dataset == dataset]
        ax_c.scatter(np.full(len(vals), i), vals.exact_label_recovery_fraction, s=18, color="#0072B2", alpha=.8)
        ax_c.plot([i-.16, i+.16], [vals.exact_label_recovery_fraction.mean()]*2, color="black", lw=1)
    ax_c.set(xticks=range(4), xticklabels=[DATASET_LABEL[x] for x in DATASET_ORDER], ylabel="Exact label recovery", title="Local stability after 5% perturbation (5 seeds per input)")
    ax_c.tick_params(axis="x", rotation=25); ax_c.set_ylim(.85, 1.005); fs.panel(ax_c, "c")
    basins = basins[basins.dataset.isin(DATASET_ORDER)].copy()
    x = np.arange(len(basins)); ax_d.bar(x-.18, basins.n_equilibrium_basins, .36, color="#E69F00")
    twin = ax_d.twinx(); twin.scatter(x+.18, basins.dominant_basin_fraction, color="#009E73", s=34)
    # An occupancy of exactly 0 or 1 would otherwise sit on the frame and be half-clipped.
    twin.set_ylim(-0.08, 1.08); twin.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    # The shared ladder hides the right spine, which is the twin's own axis line.
    twin.spines["right"].set_visible(True)
    ax_d.set(xticks=x, xticklabels=[DATASET_LABEL.get(v, v) for v in basins.dataset], ylabel="Number of basins", title="Basin topology: bars = count; dots = occupancy")
    ax_d.tick_params(axis="x", rotation=25); twin.set_ylabel("Dominant-basin fraction")
    fs.panel(ax_d, "d")
    fs.save(fig, FIG, "figure2_stability_and_controls")


def figure3() -> None:
    fs.apply(WIDTH_MM["figure3"])
    rank = pd.read_csv(TABLE / "cross_cohort_strategy_rank_concordance.csv")
    endpoint = pd.read_csv(TABLE / "cross_cohort_endpoint_replication.csv")
    summary = pd.read_csv(TABLE / "strategy_dose_response_summary.csv")
    fig = plt.figure(figsize=(7.2, 6.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_a, ax_b, ax_c, ax_d = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    rank = rank.copy(); rank["label"] = rank.source_group.str.title() + ": " + rank.endpoint.str.replace("_", " ")
    rank = rank.sort_values("strategy_sensitivity_rank_rho")
    colors = np.where(rank.top_strategy_match, "#0072B2", "#D55E00")
    y = np.arange(len(rank)); ax_a.hlines(y, 0, rank.strategy_sensitivity_rank_rho, color=colors, lw=1.4); ax_a.scatter(rank.strategy_sensitivity_rank_rho, y, c=colors, s=26)
    ax_a.set(yticks=y, yticklabels=rank.label, xlim=(-1.05, 1.05), xlabel="Strategy-sensitivity rank correlation")
    ax_a.axvline(0, color="black", lw=.6)
    ax_a.set_title("Independent-dataset rank concordance")
    # State what each rho rests on; no interval is shown because the source
    # table carries only the point estimate and its p-value.
    ax_a.text(1.0, -0.175, f"Each rho over {int(rank.n_shared_strategies.iloc[0])} shared strategies; "
              "blue = top strategy matched, orange = not",
              transform=ax_a.transAxes, ha="right", va="top", fontsize=fs.size("note"), style="italic")
    fs.panel(ax_a, "a")
    groups = ["breast", "colorectal"]
    endpoint_aggregate = endpoint.groupby(["source_group", "endpoint"], as_index=False).agg(
        median_direction_concordance=("direction_concordance", "median"),
        min_direction_concordance=("direction_concordance", "min"),
    )
    endpoint_order = ["dormancy", "ecological_diversity", "immune_pressure", "malignant_expansion", "stromal_barrier"]
    piv = endpoint_aggregate.pivot(index="endpoint", columns="source_group", values="median_direction_concordance").reindex(index=endpoint_order, columns=groups)
    # Concordance here only ever takes the values 0.5 and 1.0, so a continuous
    # sequential map would imply a gradient the data does not contain.
    values = piv.to_numpy()[np.isfinite(piv.to_numpy())]
    levels = np.sort(np.unique(values))
    cell_fill = {float(v): ("#0B3D91" if i == 0 else "#E1B700") for i, v in enumerate(levels)}
    text_fill = {float(v): ("white" if i == 0 else "black") for i, v in enumerate(levels)}
    ax_b.set(xticks=range(2), yticks=range(len(piv)))
    ax_b.set_yticklabels([x.replace("_", " ") for x in piv.index])
    ax_b.set_xticklabels(["Breast", "CRC family"])
    ax_b.set_title("Median endpoint direction concordance")
    for i in range(len(piv)):
        for j in range(2):
            value = piv.iloc[i, j]
            if pd.isna(value):
                # hatched so the empty cell cannot be read as a mid-range value
                ax_b.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#C8C8C8",
                                         edgecolor="white", hatch="///", lw=.8))
                ax_b.text(j, i, "no pair", ha="center", va="center", fontsize=fs.size("note"), style="italic")
                continue
            key = float(value)
            ax_b.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cell_fill[key],
                                     edgecolor="white", lw=.8))
            ax_b.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=fs.size("note"),
                      color=text_fill[key])
    ax_b.set(xlim=(-.5, 1.5), ylim=(len(piv) - .5, -.5))
    ax_b.tick_params(length=0)
    for spine in ax_b.spines.values():
        spine.set_visible(False)
    # No colour key: every cell already carries its printed value, and an
    # outside legend was widening the composed figure past the page column.
    fs.panel(ax_b, "b")
    selected = summary[summary.dataset.isin(DATASET_ORDER)].copy()
    placed: list[tuple[float, float]] = []
    labelled: set[str] = set()
    dx_unit = float(selected.target_fraction_dynamic_range.max() - selected.target_fraction_dynamic_range.min())
    dy_unit = float(selected.max_l1_equilibrium_shift.max() - selected.max_l1_equilibrium_shift.min())
    for _, row in selected.sort_values(["dataset", "strategy"]).iterrows():
        show = row.dataset not in labelled
        labelled.add(row.dataset)
        ax_c.scatter(row.target_fraction_dynamic_range, row.max_l1_equilibrium_shift, s=28,
                     alpha=.9, color=DATASET_COLOR[row.dataset],
                     label=DATASET_LABEL[row.dataset] if show else None)
        base = (row.target_fraction_dynamic_range, row.max_l1_equilibrium_shift)
        # Search outward in eight directions until the letter clears every label
        # already placed. A label is never dropped: an offset letter is legible,
        # a missing one silently hides a strategy from the reader.
        moved, found = base, False
        for step in range(1, 30):
            for ang in np.linspace(0, 2 * np.pi, 9)[:-1]:
                cand = (base[0] + step * 0.016 * dx_unit * np.cos(ang),
                        base[1] + step * 0.020 * dy_unit * np.sin(ang))
                if all(abs(cand[0] - p[0]) > 0.024 * dx_unit or abs(cand[1] - p[1]) > 0.026 * dy_unit
                       for p in placed):
                    moved, found = cand, True
                    break
            if found:
                break
        placed.append(moved)
        ax_c.text(moved[0], moved[1], row.strategy[0].upper(), fontsize=fs.size("note"))
    ax_c.set(xlabel="Target-fraction dynamic range", ylabel="Maximum L1 equilibrium shift")
    ax_c.set_title("Sensitivity is strategy- and dataset-specific")
    ax_c.legend(frameon=False, ncol=2, loc="upper left")
    ax_c.text(1.0, -0.185, "Letters: A attack, D dormant, I invade, N neutral, P proliferate, R resist, S support, U suppress",
              transform=ax_c.transAxes, ha="right", va="top", fontsize=fs.size("note"), style="italic")
    fs.panel(ax_c, "c")
    summary_top = rank.groupby("source_group", as_index=False).agg(
        fraction_matched=("top_strategy_match", "mean"), n_endpoints=("top_strategy_match", "size")
    )
    x = np.arange(len(summary_top))
    ax_d.bar(x, summary_top.fraction_matched, color=["#0072B2", "#E69F00"], width=.55)
    for i, row in summary_top.iterrows():
        raw = rank[rank.source_group == row.source_group].top_strategy_match.astype(int).to_numpy()
        ax_d.scatter(np.full(len(raw), i) + np.linspace(-.16, .16, len(raw)), raw, color="black",
                     s=16, zorder=3, label="Each endpoint (1 = matched, 0 = not)" if i == 0 else None)
        ax_d.text(i, row.fraction_matched + .05, f"{int(raw.sum())}/{len(raw)}", ha="center",
                  fontsize=fs.size("note"))
    ax_d.set(xticks=x, xticklabels=["Breast", "CRC family"], ylim=(0, 1.16),
             ylabel="Top-strategy match fraction")
    ax_d.set_title("Top-strategy agreement")
    ax_d.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                ncol=1, handletextpad=.4)
    fs.panel(ax_d, "d")
    fs.save(fig, FIG, "figure3_generalization")


def figure4() -> None:
    fs.apply(WIDTH_MM["figure4"])
    synthetic = pd.read_csv(OUT / "synthetic_benchmark" / "synthetic_equilibrium_recovery.csv")
    auc = pd.read_csv(OUT / "strategy_mechanism_validation" / "strategy_module_construct_validity.csv")
    squidpy = pd.read_csv(OUT / "squidpy_strategy_validation" / "squidpy_strategy_neighborhood_summary.csv")
    comm = pd.read_csv(OUT / "targeted_breast_communication" / "summary" / "locked_axis_cross_section_replication.csv")
    fig = plt.figure(figsize=(7.2, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_a, ax_b, ax_c, ax_d = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for method, sub in synthetic.groupby("method"):
        agg = sub.groupby("perturbation_fraction").exact_recovery_fraction.agg(["mean", "std"]).reset_index()
        color = {"spatial_game":"#0072B2", "majority_vote":"#009E73", "static":"#999999", "no_spatial":"#E69F00", "random_edges":"#D55E00"}.get(method, "#555555")
        ax_a.plot(agg.perturbation_fraction, agg["mean"], marker="o", ms=3, lw=1.3, color=color, label=method.replace("_", " ").title())
        ax_a.fill_between(agg.perturbation_fraction, agg["mean"]-agg["std"], agg["mean"]+agg["std"], color=color, alpha=.13)
    ax_a.set(xlabel="Initial perturbation fraction", ylabel="Exact planted-state recovery", title="Synthetic recovery boundary (12 ecologies; 5 seeds)")
    ax_a.legend(frameon=False, ncol=2, loc="lower left"); fs.panel(ax_a, "a")
    piv = auc.pivot(index="strategy", columns="dataset", values="spatial_block_auc_mean").reindex(index=STRATEGIES, columns=["breast_visium", "prostate_h5ad", "colorectal_h5ad"])
    masked = np.ma.masked_invalid(piv.to_numpy())
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#C8C8C8")
    # AUC spans 0.49-0.98; starting the scale at 0.5 keeps the visible contrast
    # where the data actually lives instead of compressing it into one hue.
    vmin, vmax = 0.45, 1.0
    im = ax_b.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax_b.set(yticks=range(8), yticklabels=[x.capitalize() for x in STRATEGIES], xticks=range(3), xticklabels=["Breast A1", "Prostate", "CRC HD"], title="Strategy-module construct consistency")
    for i in range(8):
        for j in range(3):
            value = piv.iloc[i, j]
            if pd.isna(value):
                ax_b.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor="#C8C8C8",
                                         edgecolor="white", hatch="///", lw=.8))
                ax_b.text(j, i, "no pair", ha="center", va="center", fontsize=fs.size("note"), style="italic")
                continue
            ax_b.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=fs.size("note"),
                      color=label_color(value, "viridis", vmin, vmax))
    plt.colorbar(im, ax=ax_b, fraction=.05, pad=.03, label="Spatial-block AUC")
    fs.panel(ax_b, "b")
    squidpy["label"] = squidpy.dataset.map({"breast_visium":"Breast A1", "prostate_h5ad":"Prostate", "colorectal_h5ad":"CRC HD"})
    ax_c.bar(squidpy.label, squidpy.mean_same_strategy_enrichment_z,
             color=[DATASET_COLOR[v] for v in squidpy.label])
    twin = ax_c.twinx()
    # Black markers: the per-dataset bar fills are already Okabe-Ito hues and one
    # of them would otherwise be indistinguishable from the marker colour.
    twin.scatter(squidpy.label, squidpy.max_cross_strategy_enrichment_z, color="black",
                 s=34, zorder=3)
    ax_c.set(ylabel="Same-strategy enrichment z score (bars)")
    ax_c.set_title("Spatial coherence of strategy assignments")
    twin.set_ylabel("Maximum cross-strategy z score (dots)")
    twin.spines["right"].set_visible(True)
    ax_c.tick_params(axis="x", rotation=20)
    ax_c.text(0.5, -0.235, "z scores from Squidpy nhood_enrichment, "
              f"{int(squidpy.permutations.iloc[0])} label permutations, "
              f"k={int(squidpy.graph_k.iloc[0])} neighbours",
              transform=ax_c.transAxes, ha="center", va="top", fontsize=fs.size("note"), style="italic")
    fs.panel(ax_c, "c")
    labels = comm.axis.str.replace("_", " ").str.replace("to", "->")
    values = comm[["cellchat_sections_detected", "commot_sections_detected"]].to_numpy()
    # Only the integers 1 and 2 occur, so a continuous Blues ramp invents a
    # gradient; two fixed fills plus a key state the scale honestly.
    cell_fill = {1: "#8DBFDE", 2: "#0B3D91"}
    ax_d.set(xticks=[0, 1], yticks=range(len(comm)))
    ax_d.set_xticklabels(["CellChat", "COMMOT"])
    ax_d.set_yticklabels(labels)
    ax_d.set_title("Pre-locked communication axes")
    for i in range(len(comm)):
        for j in range(2):
            key = int(values[i, j])
            ax_d.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cell_fill[key],
                                     edgecolor="white", lw=.8))
            ax_d.text(j, i, f"{key}/2", ha="center", va="center", fontsize=fs.size("note"),
                      color="white" if key == 2 else "black")
    ax_d.set(xlim=(-.5, 1.5), ylim=(len(comm) - .5, -.5))
    ax_d.set_xlabel("Related breast sections detected")
    ax_d.tick_params(length=0)
    for spine in ax_d.spines.values():
        spine.set_visible(False)
    fs.panel(ax_d, "d")
    fs.save(fig, FIG, "figure4_triangulation_and_boundary")


if __name__ == "__main__":
    figure1(); figure2(); figure3(); figure4()
    print(f"Wrote data-rich main figures to {FIG}")
