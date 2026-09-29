#!/usr/bin/env python
"""Plot orthogonal patient-derived organoid module perturbation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Journal production needs embedded outline fonts, not matplotlib's default
# Type 3 bitmaps, and one font family across every figure in the package.
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "organoid_validation"
FIG = HERE / "outputs" / "figures"
df = pd.read_csv(OUT / "pdo_expression_module_validation.csv")
df["label"] = df["module"].str.replace("_", " ")
fig, ax = plt.subplots(figsize=(8.2, 4.2), constrained_layout=True)
modules = list(df.module.unique())
x = np.arange(len(modules)); width = 0.36
for i, (dataset, part) in enumerate(df.groupby("dataset")):
    part = part.set_index("module").reindex(modules)
    delta = part["paired_delta_mean"].to_numpy()
    spread = part["paired_delta_values"].str.split(";").map(lambda xs: np.std([float(x) for x in xs], ddof=1)).to_numpy()
    offset = (i - 0.5) * width
    label = "CLDN1 knockdown" if "knockdown" in dataset else "CLDN1 antibody"
    ax.bar(x + offset, delta, width, yerr=spread, capsize=2.5, label=label,
           color="#0072B2" if i == 0 else "#D55E00", alpha=0.9)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(x, [m.replace("_", " ") for m in modules], rotation=25, ha="right")
ax.set_ylabel("Treatment - control module score")
ax.set_title("Orthogonal patient-derived organoid perturbation")
ax.legend(frameon=False)
ax.text(-0.1, 1.05, "a", transform=ax.transAxes, fontsize=14, fontweight="bold")
fig.savefig(FIG / "figure9_pdo_expression_validation.png", dpi=600, bbox_inches="tight", facecolor="white")
fig.savefig(FIG / "figure9_pdo_expression_validation.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
print(FIG / "figure9_pdo_expression_validation.png")
