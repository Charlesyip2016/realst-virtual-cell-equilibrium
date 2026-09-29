#!/usr/bin/env python
"""Run task-matched native STAGATE and LIANA checks on full breast Visium data.

The two breast sections are processed independently. STAGATE is evaluated for
representation concordance with saved ecological labels; LIANA is evaluated
with its official consensus resource restricted only to genes measured in each
full transcriptome. Neither analysis is a winner/loser performance benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import liana as li
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "outputs" / "full_transcriptome_breast_comparators"
OUT.mkdir(parents=True, exist_ok=True)

SECTIONS = {
    "breast_A1": {
        "kind": "h5ad",
        "data": PROJECT / "real_st_runs" / "breast_visium" / "raw" / "human_breast_cancer_a1_raw.h5ad",
        "history": PROJECT / "real_st_runs" / "breast_visium" / "results" / "breast_visium_a1_iteration_history.json",
    },
    "breast_A2": {
        "kind": "10x",
        "data": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "raw" / "breast_visium_a2" / "filtered_feature_bc_matrix.h5",
        "positions": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "raw" / "breast_visium_a2" / "spatial" / "tissue_positions_list.csv",
        "history": PROJECT / "real_st_runs" / "external_reproduction" / "breast_visium_a2" / "results" / "breast_visium_a2_iteration_history.json",
    },
}


def load_section(name: str, config: dict[str, Path | str]) -> tuple[ad.AnnData, pd.Series]:
    if config["kind"] == "h5ad":
        data = sc.read_h5ad(config["data"])
        if "count" in data.layers:
            data.X = data.layers["count"].copy()
        coordinates = np.asarray(data.obsm["spatial"], dtype=float)
    else:
        data = sc.read_10x_h5(config["data"])
        positions = pd.read_csv(config["positions"], header=None, index_col=0)
        positions.columns = ["in_tissue", "array_row", "array_col", "y", "x"]
        shared = data.obs_names.intersection(positions.index.astype(str))
        data = data[shared].copy()
        coordinates = positions.loc[data.obs_names, ["x", "y"]].to_numpy(dtype=float)
    terminal = pd.Series(json.loads(Path(config["history"]).read_text(encoding="utf-8"))[-1]["assignments"], name="strategy")
    shared = data.obs_names.intersection(terminal.index)
    data = data[shared].copy()
    data.obsm["spatial"] = coordinates[[i for i, spot in enumerate(data.obs_names)]] if len(coordinates) == len(data) else data.obsm["spatial"]
    data.obs["strategy"] = pd.Categorical(terminal.loc[data.obs_names].astype(str))
    data.var_names_make_unique()
    if data.n_obs < 100 or data.n_vars < 1000:
        raise ValueError(f"{name}: insufficient full transcriptome matrix")
    return data, terminal.loc[data.obs_names]


def preprocess(data: ad.AnnData, hvg: bool = False) -> ad.AnnData:
    result = data.copy()
    sc.pp.normalize_total(result, target_sum=1e4)
    sc.pp.log1p(result)
    if hvg:
        sc.pp.highly_variable_genes(result, n_top_genes=min(2500, result.n_vars), flavor="seurat")
        result = result[:, result.var["highly_variable"]].copy()
    return result


def run_stagate(name: str, data: ad.AnnData) -> dict[str, object]:
    import STAGATE_pyG
    from STAGATE_pyG.Train_STAGATE import train_STAGATE

    prepared = preprocess(data, hvg=True)
    coords = np.asarray(prepared.obsm["spatial"], dtype=float)
    distances = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = np.min(distances, axis=1)
    radius = float(np.median(nearest) * 2.2)
    STAGATE_pyG.Cal_Spatial_Net(prepared, rad_cutoff=radius, model="Radius", verbose=False)
    trained = train_STAGATE(prepared, hidden_dims=[64, 16], n_epochs=50, lr=0.001, key_added="STAGATE", random_seed=20260717, verbose=False)
    labels = data.obs.loc[trained.obs_names, "strategy"].astype(str).to_numpy()
    n_clusters = len(np.unique(labels))
    clusters = KMeans(n_clusters=n_clusters, random_state=20260717, n_init=20).fit_predict(np.asarray(trained.obsm["STAGATE"], dtype=float))
    pd.DataFrame({"spot_id": trained.obs_names, "strategy": labels, "stagate_cluster": clusters}).to_csv(OUT / f"{name}_stagate_assignments.csv", index=False)
    return {"section": name, "method": "STAGATE", "n_spots": int(trained.n_obs), "n_genes_hvg": int(trained.n_vars),
            "n_clusters": int(n_clusters), "ari_vs_terminal_strategy": float(adjusted_rand_score(labels, clusters)),
            "nmi_vs_terminal_strategy": float(normalized_mutual_info_score(labels, clusters)), "graph_radius": radius,
            "epochs": 50, "status": "completed"}


def run_liana(name: str, data: ad.AnnData) -> tuple[dict[str, object], pd.DataFrame]:
    for cls_name in ["spmatrix", "csr_matrix", "csc_matrix", "csr_array", "csc_array"]:
        cls = getattr(sp, cls_name, None)
        if cls is not None and not hasattr(cls, "A"):
            cls.A = property(lambda self: self.toarray())
    if not hasattr(np, "product"):
        np.product = np.prod
    resource = li.rs.select_resource("consensus")
    measured = set(data.var_names.astype(str).str.upper())
    resource = resource.loc[resource["ligand"].isin(measured) & resource["receptor"].isin(measured)].drop_duplicates()
    if len(resource) < 10:
        return {"section": name, "method": "LIANA", "n_spots": int(data.n_obs), "official_resource_pairs": int(len(resource)), "status": "not_run_insufficient_resource_overlap"}, pd.DataFrame()
    prepared = preprocess(data, hvg=False)
    resource_genes = pd.Index(sorted(set(resource["ligand"]).union(resource["receptor"])))
    prepared = prepared[:, prepared.var_names.isin(resource_genes)].copy()
    li.mt.rank_aggregate(prepared, groupby="strategy", resource=resource, expr_prop=0.05, min_cells=10,
                         n_perms=100, use_raw=False, verbose=False, inplace=True, seed=20260717)
    result = prepared.uns["liana_res"].copy()
    result["section"] = name
    result.to_csv(OUT / f"{name}_liana_consensus_interactions.csv", index=False)
    top = result.sort_values("magnitude_rank").head(20)
    summary = {"section": name, "method": "LIANA", "n_spots": int(data.n_obs), "official_resource_pairs": int(len(resource)),
               "reported_interactions": int(len(result)), "top_magnitude_rank": float(pd.to_numeric(top["magnitude_rank"], errors="coerce").min()),
               "status": "completed"}
    return summary, top


def main() -> int:
    summaries = []
    liana_tops = []
    for name, config in SECTIONS.items():
        data, _ = load_section(name, config)
        summaries.append(run_stagate(name, data))
        liana_summary, top = run_liana(name, data)
        summaries.append(liana_summary)
        if not top.empty:
            liana_tops.append(top)
    pd.DataFrame(summaries).to_csv(OUT / "full_transcriptome_native_comparator_summary.csv", index=False)
    if liana_tops:
        pd.concat(liana_tops, ignore_index=True).to_csv(OUT / "full_transcriptome_liana_top_interactions.csv", index=False)
    report = [
        "# Full-Transcriptome Breast Comparator Report",
        "",
        "Breast A1 and A2 were processed independently from their full Visium matrices. STAGATE embedding clusters were compared descriptively with saved terminal strategies. LIANA used the official consensus resource after filtering only to genes measured in each full matrix. These analyses test representation and communication compatibility, not superiority over the native methods' own objectives.",
        "",
        pd.DataFrame(summaries).to_csv(index=False),
        "",
        "The two sections are related public sections, not a population-level patient cohort. The terminal strategy labels derive from the ecological framework, so STAGATE agreement is construct convergence rather than external ground-truth accuracy.",
    ]
    (OUT / "FULL_TRANSCRIPTOME_BREAST_COMPARATOR_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
