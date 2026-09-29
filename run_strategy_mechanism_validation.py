#!/usr/bin/env python
"""Validate biological interpretation of terminal ecological strategies.

This is a construct-validity analysis, not an independent classifier benchmark:
the strategy definitions use pre-specified marker modules and are evaluated
against saved Real-ST terminal labels. Spatial blocks, rather than spots, are
the resampling unit for uncertainty summaries.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "outputs" / "strategy_mechanism_validation"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = {
    "breast_visium": ("breast_visium", "breast_visium_a1"),
    "prostate_h5ad": ("prostate_h5ad", "prostate_h5ad"),
    "colorectal_h5ad": ("colorectal_h5ad", "colorectal_h5ad"),
}

# These definitions are frozen from the manuscript-level strategy descriptions.
# Neutral is a low-activation reference, not a molecular cell type.
STRATEGY_MODULES = {
    "attack": ["CD8A", "GZMA", "GZMB", "PRF1", "NKG7", "IFNG"],
    "dormant": ["DDIT3", "ATF4", "HSPA5", "GADD45A", "HIF1A"],
    "invade": ["VIM", "SNAI1", "SNAI2", "ZEB1", "TWIST1", "MMP2", "MMP9"],
    "proliferate": ["MKI67", "PCNA", "TOP2A", "CCNB1", "CDK1", "AURKA", "BIRC5"],
    "resist": ["TGFB1", "FN1", "VIM", "ZEB1", "HIF1A", "PDCD1", "LAG3"],
    "support": ["COL1A1", "COL1A2", "COL3A1", "FN1", "DCN", "SPARC", "VEGFA", "ANGPT2", "PDGFB", "PDGFRA"],
    "suppress": ["FOXP3", "IL10", "CTLA4", "PDCD1", "LAG3", "TGFB1"],
}
STRATEGIES = ("attack", "dormant", "invade", "neutral", "proliferate", "resist", "support", "suppress")


def load_dataset(key: str, folder: str, name: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    base = PROJECT / "real_st_runs" / folder
    inputs = base / "inputs"
    expression_path = next(inputs.glob("*_expression.csv"))
    annotation_path = next(inputs.glob("*_annotations.csv"))
    coordinate_path = next(inputs.glob("*_coordinates.csv"))
    history_path = next((base / "results").glob("*_iteration_history.json"))
    expression = pd.read_csv(expression_path, index_col=0)
    expression.index = expression.index.astype(str).str.upper()
    annotations = pd.read_csv(annotation_path, index_col=0)
    coordinates = pd.read_csv(coordinate_path, index_col=0)
    terminal = pd.Series(json.loads(history_path.read_text(encoding="utf-8"))[-1]["assignments"], name="strategy")
    shared = expression.columns.intersection(annotations.index).intersection(coordinates.index).intersection(terminal.index)
    if len(shared) < 20:
        raise ValueError(f"{key}: too few shared spots")
    groups = annotations.loc[shared, "cell_type"].astype(str).str.lower().replace({"unknown": "unresolved"})
    return expression.loc[:, shared], terminal.loc[shared], coordinates.loc[shared, ["x", "y"]], groups


def direct_module_scores(expression: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    logged = np.log1p(expression.astype(float))
    scores = {}
    availability = []
    for strategy, genes in STRATEGY_MODULES.items():
        present = [gene for gene in genes if gene in logged.index]
        scores[strategy] = logged.loc[present].mean(axis=0) if present else pd.Series(np.nan, index=logged.columns)
        availability.append({"strategy": strategy, "n_defined_genes": len(genes), "n_available_genes": len(present), "available_genes": ";".join(present)})
    score_frame = pd.DataFrame(scores, index=logged.columns)
    score_frame["neutral"] = -score_frame.max(axis=1)
    return score_frame.reindex(columns=STRATEGIES), pd.DataFrame(availability)


def spatial_blocks(coordinates: pd.DataFrame, n_bins: int = 4) -> pd.Series:
    x = pd.qcut(coordinates["x"].rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    y = pd.qcut(coordinates["y"].rank(method="first"), q=n_bins, labels=False, duplicates="drop")
    return (x.astype(str) + "_" + y.astype(str)).rename("spatial_block")


def strategy_validation_rows(dataset: str, scores: pd.DataFrame, labels: pd.Series, blocks: pd.Series) -> list[dict[str, object]]:
    rows = []
    for strategy in STRATEGIES:
        truth = (labels == strategy).astype(int)
        if truth.sum() < 3 or truth.sum() >= len(truth) - 3:
            continue
        full_auc = float(roc_auc_score(truth, scores[strategy]))
        block_aucs = []
        for block in sorted(blocks.unique()):
            mask = blocks == block
            y = truth.loc[mask]
            if y.sum() >= 2 and y.sum() < len(y) - 2:
                block_aucs.append(float(roc_auc_score(y, scores.loc[mask, strategy])))
        positive = scores.loc[truth.astype(bool), strategy]
        negative = scores.loc[~truth.astype(bool), strategy]
        rows.append({
            "dataset": dataset,
            "strategy": strategy,
            "n_spots": int(len(truth)),
            "n_strategy_spots": int(truth.sum()),
            "module_auc_full_section": full_auc,
            "spatial_block_auc_mean": float(np.mean(block_aucs)) if block_aucs else np.nan,
            "spatial_block_auc_min": float(np.min(block_aucs)) if block_aucs else np.nan,
            "n_informative_blocks": len(block_aucs),
            "module_mean_difference": float(positive.mean() - negative.mean()),
        })
    return rows


def group_enrichment_rows(dataset: str, labels: pd.Series, groups: pd.Series) -> list[dict[str, object]]:
    rows = []
    for strategy in STRATEGIES:
        in_strategy = labels == strategy
        for group in sorted(groups.unique()):
            in_group = groups == group
            a = int((in_strategy & in_group).sum())
            b = int((in_strategy & ~in_group).sum())
            c = int((~in_strategy & in_group).sum())
            d = int((~in_strategy & ~in_group).sum())
            odds_ratio = ((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))
            rows.append({"dataset": dataset, "strategy": strategy, "cell_group": group,
                         "strategy_group_fraction": a / max(1, int(in_strategy.sum())),
                         "background_group_fraction": c / max(1, int((~in_strategy).sum())),
                         "haldane_odds_ratio": float(odds_ratio), "n_strategy_group": a})
    return rows


def write_report(validation: pd.DataFrame, enrichment: pd.DataFrame, availability: pd.DataFrame) -> None:
    median_auc = validation.groupby("dataset")["module_auc_full_section"].median().round(3).to_dict()
    weak = validation.sort_values("module_auc_full_section").head(6)
    top = enrichment.sort_values("haldane_odds_ratio", ascending=False).groupby(["dataset", "strategy"]).head(1)

    def markdown_table(frame: pd.DataFrame) -> str:
        columns = [str(column) for column in frame.columns]
        rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for values in frame.itertuples(index=False, name=None):
            rows.append("| " + " | ".join(str(value) for value in values) + " |")
        return "\n".join(rows)

    lines = [
        "# Strategy Biological Construct-Validity Report",
        "",
        "## Design",
        "",
        "Saved terminal strategies were tested against frozen, strategy-specific marker modules on the project marker panel. This is construct consistency, not an independent prediction test, because biological module definitions are part of the interpretive framework. To avoid treating spots as biological replicates, we additionally report within-spatial-block AUC summaries; no spot-level P value is presented as patient-level inference.",
        "",
        "## Summary",
        "",
        f"Median full-section module AUC by dataset: {median_auc}.",
        "",
        "The lowest module-consistency rows are retained rather than removed:",
        "",
        markdown_table(weak[["dataset", "strategy", "n_strategy_spots", "module_auc_full_section", "spatial_block_auc_mean"]]),
        "",
        "## Dominant coarse cell-group associations",
        "",
        markdown_table(top[["dataset", "strategy", "cell_group", "strategy_group_fraction", "background_group_fraction", "haldane_odds_ratio"]]),
        "",
        "## Interpretation boundary",
        "",
        "The available panel has 43-44 preselected markers and does not support reference-grade cell typing, broad pathway discovery or default-database ligand-receptor benchmarking. In particular, the prostate input has a large unresolved compartment. These results support biological interpretability of the ecological labels at the module and coarse-compartment level, but they do not establish molecular identities, causal ligand-receptor signaling or a patient-level mechanism.",
        "",
        "## Module availability",
        "",
        markdown_table(availability.drop_duplicates()),
    ]
    (OUT / "STRATEGY_BIOLOGICAL_CONSTRUCT_VALIDITY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    validation_rows: list[dict[str, object]] = []
    enrichment_rows: list[dict[str, object]] = []
    score_rows: list[pd.DataFrame] = []
    availability_rows: list[pd.DataFrame] = []
    for dataset, (folder, name) in DATASETS.items():
        expression, labels, coordinates, groups = load_dataset(dataset, folder, name)
        scores, availability = direct_module_scores(expression)
        blocks = spatial_blocks(coordinates)
        validation_rows.extend(strategy_validation_rows(dataset, scores, labels, blocks))
        enrichment_rows.extend(group_enrichment_rows(dataset, labels, groups))
        score_rows.append(pd.DataFrame({"dataset": dataset, "spot_id": scores.index, "strategy": labels.loc[scores.index].to_numpy(),
                                        "cell_group": groups.loc[scores.index].to_numpy(), "spatial_block": blocks.loc[scores.index].to_numpy()}).join(scores.reset_index(drop=True)))
        availability["dataset"] = dataset
        availability_rows.append(availability)
    validation = pd.DataFrame(validation_rows)
    enrichment = pd.DataFrame(enrichment_rows)
    availability = pd.concat(availability_rows, ignore_index=True)
    validation.to_csv(OUT / "strategy_module_construct_validity.csv", index=False)
    enrichment.to_csv(OUT / "strategy_cell_group_enrichment.csv", index=False)
    pd.concat(score_rows, ignore_index=True).to_csv(OUT / "strategy_spot_module_scores.csv", index=False)
    availability.to_csv(OUT / "strategy_module_gene_availability.csv", index=False)
    write_report(validation, enrichment, availability)
    print(f"rows={len(validation)} enrichment_rows={len(enrichment)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
