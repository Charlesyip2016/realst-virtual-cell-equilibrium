#!/usr/bin/env python
"""Run COMMOT on pre-locked CellChat pathways using identical breast inputs.

Run this file with the dedicated COMMOT interpreter, `.commot_py310/python.exe` in the
project root; the base analysis environment does not carry COMMOT.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import commot as ct
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BASE = HERE / "outputs" / "targeted_breast_communication"
OUT = BASE / "commot"
OUT.mkdir(parents=True, exist_ok=True)
SECTIONS = ("breast_A1", "breast_A2")
PATHWAYS = {"TGFb", "VEGF", "CXCL"}


def components_available(token: str, genes: set[str]) -> bool:
    return all(part in genes for part in str(token).split("_"))


def run_section(section: str) -> tuple[pd.DataFrame, dict[str, object]]:
    counts = pd.read_csv(BASE / f"{section}_targeted_counts.csv.gz", index_col=0)
    strategies = pd.read_csv(BASE / f"{section}_strategies.csv").set_index("spot_id")["strategy"]
    coords = pd.read_csv(BASE / f"{section}_coordinates.csv").set_index("spot_id")[["x", "y"]]
    shared = counts.columns.intersection(strategies.index).intersection(coords.index)
    counts = counts.loc[:, shared]
    strategies = strategies.loc[shared]
    coords = coords.loc[shared]
    genes = set(counts.index.astype(str))
    db = ct.pp.ligand_receptor_database(database="CellChat", species="human", signaling_type="Secreted Signaling")
    db.columns = ["ligand", "receptor", "pathway", "signaling_type"]
    resource = db.loc[db["pathway"].isin(PATHWAYS)].copy()
    resource = resource.loc[resource["ligand"].map(lambda x: components_available(x, genes)) & resource["receptor"].map(lambda x: components_available(x, genes))]
    resource = resource[["ligand", "receptor", "pathway"]].drop_duplicates()
    adata = ad.AnnData(X=counts.T.to_numpy(dtype=float), obs=pd.DataFrame({"strategy": strategies}, index=shared), var=pd.DataFrame(index=counts.index.astype(str)))
    adata.obsm["spatial"] = coords.to_numpy(dtype=float)
    spacing = np.linalg.norm(coords.to_numpy()[:, None, :] - coords.to_numpy()[None, :, :], axis=2)
    np.fill_diagonal(spacing, np.inf)
    dis_thr = float(np.median(np.min(spacing, axis=1)) * 2.2)
    ct.tl.spatial_communication(adata, database_name="cellchat_targeted", df_ligrec=resource, pathway_sum=True, heteromeric=True, dis_thr=dis_thr, cot_nitermax=200)
    rows = []
    labels = adata.obs["strategy"].astype(str).to_numpy()
    for key, matrix in adata.obsp.items():
        key = str(key)
        if not key.startswith("commot-cellchat_targeted-"):
            continue
        pathway = key.rsplit("-", 1)[-1]
        coo = matrix.tocoo()
        if coo.nnz == 0:
            continue
        frame = pd.DataFrame({"source": labels[coo.row], "target": labels[coo.col], "signal": coo.data})
        grouped = frame.groupby(["source", "target"], as_index=False)["signal"].sum()
        grouped["section"] = section
        grouped["commot_matrix"] = key
        grouped["pathway"] = pathway
        rows.append(grouped)
    output = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["source", "target", "signal", "section", "commot_matrix", "pathway"])
    output.to_csv(OUT / f"{section}_commot_strategy_signal.csv", index=False)
    summary = {"section": section, "n_spots": len(shared), "resource_pairs": len(resource), "distance_threshold": dis_thr, "nonzero_strategy_edges": len(output)}
    return output, summary


def main() -> int:
    frames, summary = [], []
    for section in SECTIONS:
        result, metadata = run_section(section)
        frames.append(result); summary.append(metadata)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(OUT / "commot_strategy_signal_all_sections.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "commot_targeted_run_summary.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(sorted(combined.commot_matrix.unique()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
