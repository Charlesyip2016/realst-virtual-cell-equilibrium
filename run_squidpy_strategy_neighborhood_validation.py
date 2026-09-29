#!/usr/bin/env python
"""Use Squidpy to independently audit spatial enrichment of saved strategies."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import squidpy as sq


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "outputs" / "squidpy_strategy_validation"
OUT.mkdir(parents=True, exist_ok=True)
DATASETS = {"breast_visium": "breast_visium", "prostate_h5ad": "prostate_h5ad", "colorectal_h5ad": "colorectal_h5ad"}


def main() -> int:
    summary_rows = []
    matrix_rows = []
    for dataset, folder in DATASETS.items():
        base = PROJECT / "real_st_runs" / folder
        expression = pd.read_csv(next((base / "inputs").glob("*_expression.csv")), index_col=0)
        coords = pd.read_csv(next((base / "inputs").glob("*_coordinates.csv")), index_col=0)
        terminal = pd.Series(json.loads(next((base / "results").glob("*_iteration_history.json")).read_text(encoding="utf-8"))[-1]["assignments"])
        shared = expression.columns.intersection(coords.index).intersection(terminal.index)
        adata = ad.AnnData(X=np.zeros((len(shared), 1), dtype=np.float32), obs=pd.DataFrame(index=shared))
        adata.obs["strategy"] = pd.Categorical(terminal.loc[shared].astype(str))
        adata.obsm["spatial"] = coords.loc[shared, ["x", "y"]].to_numpy(dtype=float)
        # Fixed six-neighbor graph mirrors the ecological engine's primary graph.
        sq.gr.spatial_neighbors(adata, coord_type="generic", n_neighs=6)
        sq.gr.nhood_enrichment(adata, cluster_key="strategy", n_perms=200, seed=20260717, show_progress_bar=False)
        z = pd.DataFrame(adata.uns["strategy_nhood_enrichment"]["zscore"], index=adata.obs["strategy"].cat.categories, columns=adata.obs["strategy"].cat.categories)
        for source in z.index:
            for target in z.columns:
                matrix_rows.append({"dataset": dataset, "source_strategy": source, "target_strategy": target, "squidpy_nhood_zscore": float(z.loc[source, target])})
        diagonal = np.diag(z.to_numpy(dtype=float))
        off_diagonal = z.to_numpy(dtype=float)[~np.eye(len(z), dtype=bool)]
        summary_rows.append({"dataset": dataset, "n_spots": int(adata.n_obs), "n_strategies": int(len(z)),
                             "mean_same_strategy_enrichment_z": float(np.mean(diagonal)),
                             "max_same_strategy_enrichment_z": float(np.max(diagonal)),
                             "max_cross_strategy_enrichment_z": float(np.max(off_diagonal)),
                             "graph_k": 6, "permutations": 200})
    pd.DataFrame(summary_rows).to_csv(OUT / "squidpy_strategy_neighborhood_summary.csv", index=False)
    pd.DataFrame(matrix_rows).to_csv(OUT / "squidpy_strategy_neighborhood_zscores.csv", index=False)
    report = [
        "# Squidpy Strategy-Neighbourhood Validation",
        "",
        "Squidpy `spatial_neighbors` and `nhood_enrichment` were run on the saved terminal strategy labels using a six-nearest-neighbour graph and 200 label permutations. This independently tests whether the ecological strategy labels retain non-random local spatial organisation. It is not a spatial-domain-detection accuracy comparison, because no ground-truth domains are available.",
        "",
        pd.DataFrame(summary_rows).to_csv(index=False),
        "",
        "The test assesses spatial enrichment of the existing labels; it does not validate molecular cell identity, iterative equilibrium transitions, or clinical response prediction.",
    ]
    (OUT / "SQUIDPY_STRATEGY_NEIGHBORHOOD_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
