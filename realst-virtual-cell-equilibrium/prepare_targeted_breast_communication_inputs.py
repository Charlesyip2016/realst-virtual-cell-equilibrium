#!/usr/bin/env python
"""Export identical full-transcriptome breast inputs for CellChat and COMMOT."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "outputs" / "targeted_breast_communication"
OUT.mkdir(parents=True, exist_ok=True)
PATHWAY_GENES = {"TGFB1", "TGFB2", "TGFB3", "TGFBR1", "TGFBR2", "ACVR1", "ACVR1B", "ACVR1C", "VEGFA", "VEGFB", "VEGFC", "VEGFD", "FLT1", "FLT4", "KDR", "PGF", "CXCL1", "CXCL2", "CXCL3", "CXCL5", "CXCL6", "CXCL8", "CXCL9", "CXCL10", "CXCL11", "CXCL12", "CXCR1", "CXCR2", "CXCR3", "CXCR4"}
SECTIONS = {
    "breast_A1": {"kind": "h5ad", "data": PROJECT / "real_st_runs" / "breast_visium" / "raw" / "human_breast_cancer_a1_raw.h5ad", "history": PROJECT / "real_st_runs" / "breast_visium" / "results" / "breast_visium_a1_iteration_history.json"},
    "breast_A2": {"kind": "10x", "data": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "raw" / "breast_visium_a2" / "filtered_feature_bc_matrix.h5", "positions": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "raw" / "breast_visium_a2" / "spatial" / "tissue_positions_list.csv", "history": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "results" / "breast_visium_a2_iteration_history.json"},
}


def load(name: str, cfg: dict[str, object]) -> tuple[object, pd.DataFrame, pd.Series]:
    if cfg["kind"] == "h5ad":
        data = sc.read_h5ad(cfg["data"])
        if "count" in data.layers:
            data.X = data.layers["count"].copy()
        coords = pd.DataFrame(data.obsm["spatial"], index=data.obs_names, columns=["x", "y"])
    else:
        data = sc.read_10x_h5(cfg["data"])
        pos = pd.read_csv(cfg["positions"], header=None, index_col=0)
        pos.columns = ["in_tissue", "array_row", "array_col", "y", "x"]
        shared = data.obs_names.intersection(pos.index.astype(str))
        data = data[shared].copy()
        coords = pos.loc[data.obs_names, ["x", "y"]]
    labels = pd.Series(json.loads(Path(cfg["history"]).read_text(encoding="utf-8"))[-1]["assignments"], name="strategy")
    shared = data.obs_names.intersection(labels.index).intersection(coords.index)
    data = data[shared].copy()
    coords = coords.loc[shared]
    labels = labels.loc[shared]
    data.var_names = data.var_names.astype(str).str.upper()
    data.var_names_make_unique()
    return data, coords, labels


def main() -> int:
    metadata = []
    for name, cfg in SECTIONS.items():
        data, coords, labels = load(name, cfg)
        present = [gene for gene in sorted(PATHWAY_GENES) if gene in data.var_names]
        values = data[:, present].X
        if hasattr(values, "toarray"):
            values = values.toarray()
        counts = pd.DataFrame(np.asarray(values).T, index=present, columns=data.obs_names)
        counts.to_csv(OUT / f"{name}_targeted_counts.csv.gz", compression="gzip")
        pd.DataFrame({"spot_id": data.obs_names, "strategy": labels.to_numpy()}).to_csv(OUT / f"{name}_strategies.csv", index=False)
        coords.assign(spot_id=coords.index).to_csv(OUT / f"{name}_coordinates.csv", index=False)
        metadata.append({"section": name, "n_spots": int(data.n_obs), "n_targeted_genes": len(present), "targeted_genes": ";".join(present), "locked_pathways": "TGFb;VEGF;CXCL"})
    pd.DataFrame(metadata).to_csv(OUT / "targeted_communication_input_manifest.csv", index=False)
    print(pd.DataFrame(metadata).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
