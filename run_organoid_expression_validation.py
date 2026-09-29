#!/usr/bin/env python
"""Run orthogonal patient-derived cholangiocarcinoma organoid module validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "organoid_validation"
OUT.mkdir(parents=True, exist_ok=True)
MODULES = {
    "CLDN1": ["CLDN1"],
    "EMT_invasion": ["VIM", "SNAI1", "SNAI2", "ZEB1", "ZEB2", "TWIST1", "FN1"],
    "ECM_support": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "SPARC", "FN1"],
    "proliferation": ["MKI67", "TOP2A", "CCNB1", "STMN1", "UBE2C", "CENPF"],
    "stress_dormancy": ["DDIT3", "ATF4", "HSPA5", "GADD45A", "CDKN1A"],
}


def read_counts(path: Path, sep: str) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=sep, compression="gzip")
    if "gene_name" not in frame.columns:
        raise ValueError(f"gene_name column missing: {path}")
    frame = frame.drop_duplicates("gene_name").set_index("gene_name")
    sample_cols = [c for c in frame.columns if c.upper().startswith(("PDM", "PDM17"))]
    return frame[sample_cols].apply(pd.to_numeric, errors="coerce").fillna(0)


def score_modules(counts: pd.DataFrame) -> pd.DataFrame:
    library = counts.sum(axis=0).replace(0, 1)
    log_cpm = np.log1p(counts.div(library, axis=1) * 1e6)
    scores = {}
    for module, genes in MODULES.items():
        available = [g for g in genes if g in log_cpm.index]
        scores[module] = log_cpm.loc[available].mean(axis=0) if available else pd.Series(np.nan, index=log_cpm.columns)
    return pd.DataFrame(scores)


def paired_result(scores: pd.DataFrame, controls: list[str], treatments: list[str], dataset: str) -> list[dict]:
    rows = []
    for module in scores.columns:
        control = scores.loc[controls, module].to_numpy(float)
        treatment = scores.loc[treatments, module].to_numpy(float)
        delta = treatment - control
        test = wilcoxon(delta, alternative="two-sided", zero_method="wilcox", method="auto") if np.any(delta != 0) else None
        rows.append({"dataset": dataset, "module": module, "n_pairs": len(delta),
                     "control_mean": float(control.mean()), "treatment_mean": float(treatment.mean()),
                     "paired_delta_mean": float(delta.mean()), "paired_delta_values": ";".join(f"{x:.5f}" for x in delta),
                     "wilcoxon_p": float(test.pvalue) if test else 1.0})
    return rows


def main() -> int:
    c1 = read_counts(HERE / "validation_data" / "GSE312713" / "GSE312713_gene_count.tsv.gz", "\t")
    c2 = read_counts(HERE / "validation_data" / "GSE261997" / "GSE261997_gene_counts.csv.gz", "\t")
    s1, s2 = score_modules(c1), score_modules(c2)
    rows = paired_result(s1, ["PDM217_CTL1", "PDM217_CTL2", "PDM217_CTL3"], ["PDM217_sh1", "PDM217_sh2", "PDM217_sh3"], "GSE312713_CLDN1_knockdown")
    rows += paired_result(s2, ["PDM17_ctl1", "PDM17_ctl2", "PDM17_ctl3"], ["PDM17_H3L31", "PDM17_H3L32", "PDM17_H3L33"], "GSE261997_CLDN1_antibody")
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "pdo_expression_module_validation.csv", index=False)
    s1.assign(dataset="GSE312713").to_csv(OUT / "GSE312713_module_scores.csv")
    s2.assign(dataset="GSE261997").to_csv(OUT / "GSE261997_module_scores.csv")
    report = [
        "# Patient-derived organoid expression validation",
        "",
        "GSE312713 and GSE261997 were analysed as orthogonal, non-spatial perturbation datasets. The analysis used three matched control-treatment replicates per dataset and pre-specified modules for CLDN1, EMT/invasion, ECM/support, proliferation and stress/dormancy.",
        "",
        "The datasets do not provide a direct spatial organoid equilibrium test. Results therefore support module-level perturbation direction only and are not interpreted as clinical or spatial validation.",
        "",
        result.to_csv(index=False),
        "",
    ]
    (OUT / "PDO_EXPRESSION_VALIDATION_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"datasets=2 rows={len(result)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
