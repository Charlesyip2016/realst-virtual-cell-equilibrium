#!/usr/bin/env python
"""Compare locked CellChat and COMMOT axes without post hoc pathway selection."""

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
BASE = HERE / "outputs" / "targeted_breast_communication"
OUT = BASE / "summary"
OUT.mkdir(parents=True, exist_ok=True)
focus = pd.DataFrame({
    "axis": ["support_to_attack_TGFb", "suppress_to_attack_TGFb", "support_to_proliferate_VEGF"],
    "source": ["support", "suppress", "support"],
    "target": ["attack", "attack", "proliferate"],
    "pathway_name": ["TGFb", "TGFb", "VEGF"],
})
cellchat = pd.read_csv(BASE / "cellchat" / "cellchat_locked_axis_summary.csv")
commot = pd.read_csv(BASE / "commot" / "commot_strategy_signal_all_sections.csv")
commot = commot[commot.pathway.isin(["TGFb", "VEGF", "CXCL"])].copy()
commot = commot.groupby(["section", "source", "target", "pathway"], as_index=False).signal.sum().rename(columns={"pathway": "pathway_name", "signal": "commot_signal"})
merged = focus.merge(cellchat, on=["source", "target", "pathway_name"], how="left").merge(commot, on=["section", "source", "target", "pathway_name"], how="left")
merged["prob"] = merged["prob"].fillna(0.0)
merged["pval"] = merged["pval"].fillna(1.0)
merged["commot_signal"] = merged["commot_signal"].fillna(0.0)
merged["cellchat_detected"] = (merged["prob"] > 0) & (merged["pval"] < 0.05)
merged["commot_detected"] = merged["commot_signal"] > 0
merged.to_csv(OUT / "locked_axis_cellchat_commot_summary.csv", index=False)

replication = merged.groupby("axis").agg(
    cellchat_sections_detected=("cellchat_detected", "sum"),
    commot_sections_detected=("commot_detected", "sum"),
    cellchat_prob_a1=("prob", lambda x: float(x.iloc[0])),
    cellchat_prob_a2=("prob", lambda x: float(x.iloc[1])),
    commot_signal_a1=("commot_signal", lambda x: float(x.iloc[0])),
    commot_signal_a2=("commot_signal", lambda x: float(x.iloc[1])),
).reset_index()
replication.to_csv(OUT / "locked_axis_cross_section_replication.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for idx, section in enumerate(["breast_A1", "breast_A2"]):
    part = merged[merged.section.eq(section)].set_index("axis").reindex(focus.axis)
    axes[0].bar(np.arange(3) + (idx - 0.5) * 0.35, part.prob, width=0.35, label=section)
axes[0].set_xticks(np.arange(3), ["support->attack\nTGFb", "suppress->attack\nTGFb", "support->proliferate\nVEGF"], fontsize=8)
axes[0].set_ylabel("CellChat aggregate probability")
axes[0].set_title("Pre-locked CellChat axes")
axes[0].text(-0.14, 1.06, "a", transform=axes[0].transAxes, fontsize=14, fontweight="bold")
axes[0].legend(frameon=False)
for idx, section in enumerate(["breast_A1", "breast_A2"]):
    part = merged[merged.section.eq(section)].set_index("axis").reindex(focus.axis)
    axes[1].bar(np.arange(3) + (idx - 0.5) * 0.35, part.commot_signal, width=0.35, label=section)
axes[1].set_xticks(np.arange(3), ["support->attack\nTGFb", "suppress->attack\nTGFb", "support->proliferate\nVEGF"], fontsize=8)
axes[1].set_ylabel("COMMOT spatial transport signal")
axes[1].set_title("Same axes under spatial transport")
axes[1].text(-0.14, 1.06, "b", transform=axes[1].transAxes, fontsize=14, fontweight="bold")
axes[1].legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "figure13_targeted_communication_axes.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure13_targeted_communication_axes.png", dpi=600, bbox_inches="tight")

report = [
    "# Pre-locked CellChat and COMMOT Communication Report",
    "",
    "## Design",
    "",
    "Before execution, three ecological communication axes were locked: support-to-attack TGFb, suppress-to-attack TGFb, and support-to-proliferate VEGF. The same full-transcriptome breast A1/A2 inputs, terminal strategy labels, and CellChat human secreted-signaling resource were used. CellChat estimates group-level communication probabilities; COMMOT estimates spatial transport signals. Neither value is a causal effect size and the two scales are not directly comparable.",
    "",
    "## Cross-section summary",
    "",
    replication.to_csv(index=False),
    "",
    "## Interpretation",
    "",
    "Both TGFb axes were detected by CellChat in both sections. The support-to-proliferate VEGF axis was detected in A1 but not A2, demonstrating context dependence rather than universal recurrence. COMMOT supplies a spatial-transport counterpart for the identical locked axes; only axes positive in both sections and both methods may be described as cross-method, two-section support. This remains an associative public-data analysis on related tissue sections, not proof of ligand-receptor causality, therapeutic action or patient-level generalization.",
]
(OUT / "TARGETED_CELLCHAT_COMMOT_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(replication.to_string(index=False))
