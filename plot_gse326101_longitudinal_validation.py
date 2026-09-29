#!/usr/bin/env python
"""Plot the descriptive GSE326101 patient-0022 module audit."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Journal production needs embedded outline fonts, not matplotlib's default
# Type 3 bitmaps, and one font family across every figure in the package.
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "gse326101_longitudinal"
df = pd.read_csv(OUT / "GSE326101_0022_module_delta.csv")
colors = ["#0072B2" if x >= 0 else "#D55E00" for x in df.delta_post_minus_pre]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.barh(df.module.str.replace("_", " "), df.delta_post_minus_pre, color=colors, edgecolor="none")
ax.axvline(0, color="#333333", linewidth=0.8)
ax.set_xlabel("0022 post - pre module score")
ax.set_ylabel("")
ax.set_title("GSE326101: one-patient longitudinal expression audit")
ax.text(0.01, -0.20, "Expression-level endpoint check; no tissue coordinates were available in the GEO supplementary files.",
        transform=ax.transAxes, fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "figure10_gse326101_longitudinal_audit.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure10_gse326101_longitudinal_audit.png", dpi=600, bbox_inches="tight")
plt.close(fig)
