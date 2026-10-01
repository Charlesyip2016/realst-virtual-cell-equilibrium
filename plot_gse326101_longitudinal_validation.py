#!/usr/bin/env python
"""Plot the descriptive GSE326101 patient-0022 module audit."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import figure_style as fs


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "gse326101_longitudinal"
# Export width measured from the shipped PDF MediaBox; it sets the size uplift that
# keeps the smallest text above the journal floor at 190 mm.
WIDTH_MM = 183.1
fs.apply(WIDTH_MM)

df = pd.read_csv(OUT / "GSE326101_0022_module_delta.csv")
colors = ["#0072B2" if x >= 0 else "#D55E00" for x in df.delta_post_minus_pre]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.barh(df.module.str.replace("_", " "), df.delta_post_minus_pre, color=colors, edgecolor="none")
ax.axvline(0, color="#333333", linewidth=0.8)
ax.set_xlabel("0022 post - pre module score")
ax.set_ylabel("")
ax.set_title("GSE326101: one-patient longitudinal expression audit")
ax.text(0.01, -0.20, "Expression-level endpoint check; no tissue coordinates were available in the GEO supplementary files.",
        transform=ax.transAxes, fontsize=fs.size("note"), color="#555555")
fig.tight_layout()
fs.save(fig, OUT, "figure10_gse326101_longitudinal_audit")
