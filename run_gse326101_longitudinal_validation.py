#!/usr/bin/env python
"""Run a leakage-controlled paired expression audit for GSE326101 patient 0022.

The GEO supplementary files contain filtered Visium feature-barcode matrices but
no tissue-position table. This script therefore reports patient-level module
changes only; it does not construct a spatial graph or claim spatial validation.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse


HERE = Path(__file__).resolve().parent
DATA = HERE / "validation_data" / "GSE326101"
OUT = HERE / "outputs" / "gse326101_longitudinal"
OUT.mkdir(parents=True, exist_ok=True)

# Frozen before reading the post-treatment matrix. These are endpoint proxies,
# not molecular identities of the virtual agents.
MODULES = {
    "malignant_expansion": ["MKI67", "TOP2A", "CCNB1", "STMN1", "UBE2C", "CENPF", "EPCAM", "KRT19"],
    "immune_pressure": ["CD3D", "CD3E", "CD8A", "NKG7", "GZMB", "PRF1", "CCL5"],
    "stromal_barrier": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "SPARC", "FN1", "TGFB1"],
    "dormancy_stress": ["BCL2", "KLF6", "NR4A1", "DDIT3", "HIF1A", "SLC2A1", "JUN", "FOS"],
    "epithelial_integrity": ["EPCAM", "KRT8", "KRT18", "KRT19", "CLDN1", "MUC1"],
}


def load_h5(path: Path) -> tuple[pd.DataFrame, list[str]]:
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        shape = tuple(int(x) for x in matrix["shape"][:])
        values = np.asarray(matrix["data"][:])
        indices = np.asarray(matrix["indices"][:])
        indptr = np.asarray(matrix["indptr"][:])
        # Cell Ranger H5 stores genes x barcodes in CSC format.
        counts = sparse.csc_matrix((values, indices, indptr), shape=shape).toarray()
        genes = [x.decode() if isinstance(x, bytes) else str(x) for x in matrix["features"]["name"][:]]
        barcodes = [x.decode() if isinstance(x, bytes) else str(x) for x in matrix["barcodes"][:]]
    frame = pd.DataFrame(counts, index=genes, columns=barcodes)
    frame = frame[~frame.index.duplicated(keep="first")]
    return frame, genes


def score_modules(counts: pd.DataFrame) -> pd.DataFrame:
    library = counts.sum(axis=0).replace(0, 1.0)
    log_cpm = np.log1p(counts.div(library, axis=1) * 1e4)
    rows = {}
    for module, genes in MODULES.items():
        available = [gene for gene in genes if gene in log_cpm.index]
        rows[module] = log_cpm.loc[available].mean(axis=0) if available else pd.Series(np.nan, index=log_cpm.columns)
    return pd.DataFrame(rows)


def main() -> int:
    files = {
        "pre": DATA / "GSM9622955_0022_pre_filtered_feature_bc_matrix.h5",
        "post": DATA / "GSM9622954_0022_post_filtered_feature_bc_matrix.h5",
    }
    all_scores = []
    availability = []
    for timepoint, path in files.items():
        if not path.exists():
            raise FileNotFoundError(path)
        counts, _ = load_h5(path)
        scores = score_modules(counts)
        scores.insert(0, "barcode", scores.index)
        scores.insert(0, "timepoint", timepoint)
        scores.insert(0, "patient", "0022")
        all_scores.append(scores)
        for module, genes in MODULES.items():
            availability.append({"patient": "0022", "timepoint": timepoint, "module": module,
                                 "available_genes": ";".join(gene for gene in genes if gene in counts.index),
                                 "n_available": sum(gene in counts.index for gene in genes),
                                 "n_barcodes": counts.shape[1]})

    scores = pd.concat(all_scores, ignore_index=True)
    scores.to_csv(OUT / "GSE326101_0022_spot_module_scores.csv", index=False)
    pd.DataFrame(availability).to_csv(OUT / "GSE326101_module_gene_availability.csv", index=False)

    summary_rows = []
    pre = scores[scores.timepoint == "pre"].set_index("barcode")
    post = scores[scores.timepoint == "post"].set_index("barcode")
    for module in MODULES:
        pre_mean = float(pre[module].mean())
        post_mean = float(post[module].mean())
        summary_rows.append({"patient": "0022", "comparison": "0022_post_minus_0022_pre",
                             "module": module, "n_pre_barcodes": len(pre), "n_post_barcodes": len(post),
                             "pre_mean": pre_mean, "post_mean": post_mean,
                             "delta_post_minus_pre": post_mean - pre_mean,
                             "direction": "increase" if post_mean > pre_mean else "decrease" if post_mean < pre_mean else "unchanged"})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "GSE326101_0022_module_delta.csv", index=False)
    report = [
        "# GSE326101 longitudinal validation report",
        "",
        "GSE326101 contains an explicit same-patient pair for patient 0022: GSM9622955 (0022_pre) and GSM9622954 (0022_post). The public supplementary files provide filtered Visium feature-barcode matrices and tissue images, but no tissue-position table. The analysis therefore remains an expression-level longitudinal endpoint audit and does not construct a spatial graph.",
        "",
        "Module definitions were frozen before the post-treatment matrix was read. Scores are mean log1p counts-per-million across available genes. Because there is one paired patient and the pre/post barcode sets are not cell-matched, results are descriptive and no spot-level P value is reported. Barcodes and spots are not treated as independent patients.",
        "",
        "## Accession audit",
        "",
        "- GEO series: GSE326101",
        "- Patient pair: 0022_pre / 0022_post",
        "- Pre sample: GSM9622955",
        "- Post sample: GSM9622954",
        "- Platform: Visium, GPL24676",
        "- Spatial coordinates: not present in downloaded supplementary files",
        "",
        "## Module-level result",
        "",
        summary.to_csv(index=False),
        "",
        "## Evidence boundary",
        "",
        "This analysis supports an independent patient-level longitudinal expression check of pre-specified ecological endpoint proxies. It does not establish longitudinal spatial remodeling, treatment efficacy, clinical prediction, or causal action of any individual strategy. A true spatial validation requires a coordinate-linked matrix or image-registration workflow from the data depositor.",
    ]
    (OUT / "GSE326101_LONGITUDINAL_VALIDATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"patient=0022 pre_barcodes={len(pre)} post_barcodes={len(post)} modules={len(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
