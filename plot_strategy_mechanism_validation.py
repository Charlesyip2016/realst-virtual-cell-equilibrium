#!/usr/bin/env python
"""Render a compact construct-validity figure for ecological strategies."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_style as fs


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "strategy_mechanism_validation"
# Export width measured from the shipped PDF MediaBox. This figure is far past the
# 190 mm column, so figure_style inflates the whole ladder to keep the smallest text
# above the journal floor once the typesetter shrinks it.
WIDTH_MM = 216.4
fs.apply(WIDTH_MM)

frame = pd.read_csv(OUT / "strategy_module_construct_validity.csv")
order = ["attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress"]
datasets = ["breast_visium", "prostate_h5ad", "colorectal_h5ad"]
matrix = frame.pivot(index="dataset", columns="strategy", values="module_auc_full_section").reindex(index=datasets, columns=order)

fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), gridspec_kw={"width_ratios": [1.3, 1]})
image = axes[0].imshow(matrix.to_numpy(), vmin=0.5, vmax=1.0, cmap="YlGnBu", aspect="auto")
axes[0].set_xticks(np.arange(len(order)), [x.replace("_", " ") for x in order], rotation=40, ha="right")
axes[0].set_yticks(np.arange(len(datasets)), ["Breast A1", "Prostate", "CRC HD"])
axes[0].set_title("Strategy-module construct consistency (AUC)")
fs.panel(axes[0], "a")
for i in range(matrix.shape[0]):
    for j in range(matrix.shape[1]):
        value = matrix.iloc[i, j]
        axes[0].text(j, i, "NA" if pd.isna(value) else f"{value:.2f}", ha="center", va="center",
                     fontsize=fs.size("note"),
                     color="white" if not pd.isna(value) and value > 0.77 else "black")
fig.colorbar(image, ax=axes[0], label="full-section AUC")

summary = frame.groupby("dataset").agg(median_auc=("module_auc_full_section", "median"),
                                        min_auc=("module_auc_full_section", "min"),
                                        blocks=("n_informative_blocks", "median")).reindex(datasets)
axes[1].bar(np.arange(len(datasets)) - 0.17, summary.median_auc, width=0.34, color="#0072B2", label="median AUC")
axes[1].bar(np.arange(len(datasets)) + 0.17, summary.min_auc, width=0.34, color="#D55E00", label="minimum AUC")
axes[1].axhline(0.5, color="#444444", linewidth=0.8, linestyle="--")
axes[1].set_ylim(0.45, 1.03)
axes[1].set_xticks(np.arange(len(datasets)), ["Breast A1", "Prostate", "CRC HD"])
axes[1].set_ylabel("AUC")
axes[1].set_title("Consistency boundary retained")
fs.panel(axes[1], "b")
axes[1].legend(frameon=False)
axes[1].text(0.02, -0.22, "Spatial-block summaries are descriptive; spots are not patient replicates.",
             transform=axes[1].transAxes, fontsize=fs.size("note"), color="#555555")
fig.tight_layout()
fs.save(fig, OUT, "figure11_strategy_construct_validity")
