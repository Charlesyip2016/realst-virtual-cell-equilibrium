#!/usr/bin/env python
"""Compare locked CellChat and COMMOT axes without post hoc pathway selection."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import figure_style as fs


HERE = Path(__file__).resolve().parent
BASE = HERE / "outputs" / "targeted_breast_communication"
OUT = BASE / "summary"
OUT.mkdir(parents=True, exist_ok=True)
# Export width measured from the shipped PDF MediaBox; it sets the size uplift that
# keeps the smallest text above the journal floor at 190 mm.
WIDTH_MM = 233.9
fs.apply(WIDTH_MM)
# The CSV carries raw section keys; the figure shows the same names every other shipped
# figure uses, so the legend does not introduce a third spelling of the sections.
SECTION_LABEL = {"breast_A1": "Breast A1", "breast_A2": "Breast A2"}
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

fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.5))
for idx, section in enumerate(["breast_A1", "breast_A2"]):
    part = merged[merged.section.eq(section)].set_index("axis").reindex(focus.axis)
    axes[0].bar(np.arange(3) + (idx - 0.5) * 0.35, part.prob, width=0.35,
                label=SECTION_LABEL[section])
axes[0].set_xticks(np.arange(3), ["support->attack\nTGFb", "suppress->attack\nTGFb", "support->proliferate\nVEGF"],
                   fontsize=fs.size("tick"))
axes[0].set_ylabel("CellChat aggregate probability")
axes[0].set_title("Pre-locked CellChat axes")
fs.panel(axes[0], "a")
axes[0].legend(frameon=False)
for idx, section in enumerate(["breast_A1", "breast_A2"]):
    part = merged[merged.section.eq(section)].set_index("axis").reindex(focus.axis)
    axes[1].bar(np.arange(3) + (idx - 0.5) * 0.35, part.commot_signal, width=0.35,
                label=SECTION_LABEL[section])
axes[1].set_xticks(np.arange(3), ["support->attack\nTGFb", "suppress->attack\nTGFb", "support->proliferate\nVEGF"],
                   fontsize=fs.size("tick"))
axes[1].set_ylabel("COMMOT spatial transport signal")
axes[1].set_title("Same axes under spatial transport")
fs.panel(axes[1], "b")
axes[1].legend(frameon=False)
fig.tight_layout()
fs.save(fig, OUT, "figure13_targeted_communication_axes")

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
