#!/usr/bin/env python
"""Summarize and plot full-transcriptome breast native-comparator outputs."""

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
OUT = HERE / "outputs" / "full_transcriptome_breast_comparators"
summary = pd.read_csv(OUT / "full_transcriptome_native_comparator_summary.csv")
a1 = pd.read_csv(OUT / "breast_A1_liana_consensus_interactions.csv")
a2 = pd.read_csv(OUT / "breast_A2_liana_consensus_interactions.csv")
key = ["ligand_complex", "receptor_complex", "source", "target"]
a1["rank_a1"] = a1["magnitude_rank"].rank(method="min")
a2["rank_a2"] = a2["magnitude_rank"].rank(method="min")
merged = a1[key + ["rank_a1"]].merge(a2[key + ["rank_a2"]], on=key)
top20 = merged[(merged.rank_a1 <= 20) & (merged.rank_a2 <= 20)].sort_values(["rank_a1", "rank_a2"])
top20.to_csv(OUT / "liana_top20_replicated_interactions.csv", index=False)
dominant_pair = top20.groupby(["ligand_complex", "receptor_complex"]).size().sort_values(ascending=False)
dominant_name = "none" if dominant_pair.empty else f"{dominant_pair.index[0][0]}-{dominant_pair.index[0][1]}"
dominant_count = 0 if dominant_pair.empty else int(dominant_pair.iloc[0])

stagate = summary[summary.method.eq("STAGATE")].copy()
meta = pd.DataFrame([{
    "sections": 2,
    "liana_official_resource_pairs_per_section": int(summary.loc[summary.method.eq("LIANA"), "official_resource_pairs"].min()),
    "liana_reported_interactions_a1": int(summary.loc[(summary.section.eq("breast_A1")) & summary.method.eq("LIANA"), "reported_interactions"].iloc[0]),
    "liana_reported_interactions_a2": int(summary.loc[(summary.section.eq("breast_A2")) & summary.method.eq("LIANA"), "reported_interactions"].iloc[0]),
    "liana_top20_overlap": int(len(top20)),
    "liana_top20_dominant_pair": dominant_name,
    "liana_top20_dominant_pair_count": dominant_count,
}])
meta.to_csv(OUT / "full_transcriptome_comparator_replication_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
x = np.arange(len(stagate))
axes[0].bar(x - 0.17, stagate.ari_vs_terminal_strategy, width=0.34, label="ARI", color="#0072B2")
axes[0].bar(x + 0.17, stagate.nmi_vs_terminal_strategy, width=0.34, label="NMI", color="#D55E00")
axes[0].set_xticks(x, ["Breast A1", "Breast A2"])
axes[0].set_ylim(0, 0.18)
axes[0].set_ylabel("agreement with terminal strategy")
axes[0].set_title("STAGATE representation is complementary")
axes[0].text(-0.14, 1.06, "a", transform=axes[0].transAxes, fontsize=14, fontweight="bold")
axes[0].legend(frameon=False)

axes[1].bar(["shared top-20", "other top-20 entries"], [len(top20), 20 - len(top20)], color=["#009E73", "#999999"])
axes[1].set_ylim(0, 22)
axes[1].set_ylabel("LIANA interactions")
axes[1].set_title("Official-resource LIANA ranking replication")
axes[1].text(-0.14, 1.06, "b", transform=axes[1].transAxes, fontsize=14, fontweight="bold")
axes[1].text(0, len(top20) + 0.7, f"{len(top20)}/20", ha="center")
axes[1].text(0.5, -0.22, f"Top signals were dominated by {dominant_name} ({dominant_count}/{len(top20)} shared).",
             transform=axes[1].transAxes, ha="center", fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "figure12_full_transcriptome_native_comparators.pdf", bbox_inches="tight")
fig.savefig(OUT / "figure12_full_transcriptome_native_comparators.png", dpi=600, bbox_inches="tight")

report = [
    "# Full-Transcriptome Breast Native-Comparator Interpretation",
    "",
    "Two breast Visium sections were analysed independently using their full transcriptomes. This is an upgrade from the 43-44 marker inputs used by the ecological engine.",
    "",
    "## STAGATE",
    "",
    stagate[["section", "n_spots", "n_genes_hvg", "ari_vs_terminal_strategy", "nmi_vs_terminal_strategy", "epochs"]].to_csv(index=False),
    "",
    "Low ARI/NMI means that an unsupervised STAGATE domain embedding does not reproduce the ecological terminal labels as a one-to-one partition. This is expected for complementary output types and is not evidence of inferior STAGATE domain detection, because no ground-truth domains were supplied.",
    "",
    "## LIANA",
    "",
    meta.to_csv(index=False),
    "",
    f"LIANA used its official consensus resource after gene-measurement filtering and produced reproducible high-rank interactions across the two sections. However, {dominant_count} of the {len(top20)} shared top-20 entries were {dominant_name}. This broad, expression-driven interaction should not be presented as a strategy-specific causal mechanism. The analysis establishes that full-transcriptome native communication inference is feasible and reproducible in the breast sections, while also showing why ecological dynamics cannot be reduced to a single top ligand-receptor pair.",
    "",
    "## Evidence boundary",
    "",
    "The two sections are not independent patients. LIANA rankings are database-based association scores, and STAGATE clusters are unsupervised representations. Neither analysis validates clinical response, causal cell communication, or superiority of the ecological game framework.",
]
(OUT / "FULL_TRANSCRIPTOME_BREAST_NATIVE_COMPARATOR_INTERPRETATION.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print(meta.to_string(index=False))
