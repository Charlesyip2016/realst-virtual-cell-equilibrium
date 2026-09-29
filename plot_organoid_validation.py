#!/usr/bin/env python
"""Plot the GSE307588 organoid perturbation benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "organoid_validation"
FIG = HERE / "outputs" / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 11, "pdf.fonttype": 42, "ps.fonttype": 42})


def main() -> int:
    sample = pd.read_csv(OUT / "organoid_sample_level_predictions.csv")
    comp = pd.read_csv(OUT / "organoid_condition_direction_comparison.csv")
    groups = sorted(comp.panel.unique())
    names = {"32419": "25-day panel 32419", "32459": "20/25-day panel 32459"}
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 3.3), constrained_layout=True)

    # Observed condition shift versus model displacement at the largest fixed bias.
    observed, predicted = [], []
    for panel in groups:
        c = comp[(comp.panel.astype(str) == str(panel)) & (comp.bias_level == 0.60)].iloc[0]
        observed.append(c.observed_delta_injury); predicted.append(c.predicted_delta_injury)
    x = np.arange(len(groups)); width = 0.35
    ax[0].bar(x - width / 2, observed, width, label="Observed hypoxia shift", color="#0072B2")
    ax[0].bar(x + width / 2, predicted, width, label="Predicted shift", color="#D55E00")
    ax[0].set_xticks(x, [names.get(str(g), str(g)) for g in groups], rotation=20, ha="right")
    ax[0].set_ylabel("Change in injury-state fraction"); ax[0].set_title("Observed versus predicted perturbation")
    ax[0].legend(frameon=False, fontsize=7)

    for panel, part in comp.groupby("panel"):
        part = part.sort_values("bias_level")
        ax[1].plot(part.bias_level, part.direction_cosine, marker="o", linewidth=1.8, label=names.get(str(panel), str(panel)))
    ax[1].axhline(0, color="black", linewidth=0.7); ax[1].set_ylim(-1, 1)
    ax[1].set_xlabel("Pre-specified perturbation bias"); ax[1].set_ylabel("Direction cosine")
    ax[1].set_title("Bias sensitivity of external direction")
    ax[1].legend(frameon=False, fontsize=7)

    # Expression-module directionality is shown as an orthogonal check.
    rows = []
    for panel, part in sample[sample.perturbation == "hypoxia"].groupby("panel"):
        h = part[part.condition.str.contains("h") & ~part.condition.str.contains("imacs")]
        n = part[part.condition.str.contains("n") & ~part.condition.str.contains("imacs")]
        if h.empty or n.empty: continue
        for module in ["hypoxia_injury", "immune", "proliferation"]:
            rows.append({"panel": str(panel), "module": module, "delta": h[f"module_{module}"].mean() - n[f"module_{module}"].mean()})
    module = pd.DataFrame(rows)
    piv = module.pivot(index="module", columns="panel", values="delta")
    piv.plot(kind="bar", ax=ax[2], color=["#0072B2", "#D55E00"], width=0.72)
    ax[2].set_xticklabels([x.replace("_", " ") for x in piv.index], rotation=25, ha="right")
    ax[2].set_ylabel("Module score change"); ax[2].set_title("Orthogonal expression response")
    ax[2].legend([names.get(str(x), str(x)) for x in piv.columns], frameon=False, fontsize=7)
    for a, letter in zip(ax, "abc"): a.text(-0.13, 1.06, letter, transform=a.transAxes, fontsize=14, fontweight="bold")
    fig.savefig(FIG / "figure8_organoid_perturbation_validation.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "figure8_organoid_perturbation_validation.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    module.to_csv(OUT / "organoid_module_directionality.csv", index=False)
    print("wrote", FIG / "figure8_organoid_perturbation_validation.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
