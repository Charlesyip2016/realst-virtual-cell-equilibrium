# Task-Matched External-Methods Audit

## Scope

The ecological game framework is not a spatial-domain classifier or a ligand-receptor database inference engine. Comparisons must therefore be made on outputs that the compared method is designed to produce. This audit separates executable validation from claims that the current reduced input cannot support.

| Method | Native purpose | Current 43-44 marker input | Evidence retained in this study | Prohibited claim |
| --- | --- | --- | --- | --- |
| Squidpy | spatial graph statistics and neighbourhood enrichment | sufficient for coordinate-plus-label enrichment | Native six-neighbour, 200-permutation strategy-neighbourhood test on all three main datasets | not a domain-detection accuracy contest |
| STAGATE | spatial representation and domain detection | reduced panel is not a reference-grade domain benchmark; full breast A1/A2 matrices are available | Full-transcriptome native run on both breast sections; ARI/NMI versus terminal strategies are descriptive representation concordance only | no superiority over STAGATE on segmentation/domain recovery |
| Seurat/BayesSpace | expression/spatial-domain analyses | executable, but no ground-truth domains in the project inputs | Existing same-input operational runs retained outside the primary evidence chain | no ARI/NMI “winner” claim against coarse annotations |
| LIANA | consensus ligand-receptor inference | insufficient on marker exports; full breast A1/A2 matrices support official-resource inference | Native official-consensus runs on A1/A2 with measured-gene filtering; recurrence is reported with pathway-dominance boundary | no LIANA communication-performance comparison or causal LR claim |
| COMMOT | spatial ligand-receptor transport | insufficient for broad official-resource transport benchmarking | feasibility boundary recorded; compact proxy runs are not primary evidence | no COMMOT transport-performance comparison |
| CellChat | cell-cell communication inference | insufficient for robust database-wide inference on the reduced panel | feasibility boundary recorded | no CellChat network-performance comparison |
| NicheNet | ligand-to-target activity inference | insufficient for database-backed ligand-target activity because the package resources and target coverage are unavailable in the project panel | feasibility boundary recorded | no NicheNet activity-performance comparison |

## Implemented Native Squidpy Test

`run_squidpy_strategy_neighborhood_validation.py` uses saved terminal strategies, observed coordinates, a six-nearest-neighbour graph and 200 label permutations. Its valid question is: “are the labels spatially organised beyond random placement?” It does not use gene expression to infer a new domain and therefore cannot establish domain-detection accuracy.

## Why Proxy Comparisons Are Excluded From Primary Claims

The historic project comparison used compact proxy ligand-receptor resources for some tools. Such runs are useful software smoke tests, but not fair tests of LIANA, COMMOT or NicheNet. The primary paper should instead cite the feasibility boundary and reserve direct database-backed communication benchmarking for complete transcriptomes with matched cell-type annotations.

## Full-Transcriptome Breast Upgrade

Breast A1 and A2 contain full Visium matrices and were therefore analysed separately with native STAGATE and official-resource LIANA. STAGATE clusters had limited concordance with terminal strategies, supporting the interpretation that a domain embedding and an ecological-state layer are complementary outputs. LIANA retained 3,580 official resource pairs in each section and 15 of its top 20 interactions recurred, but all shared entries were HLA-B-CANX. This is reproducible database-backed communication output, not strategy-specific causal evidence. The detailed result is reported in `FULL_TRANSCRIPTOME_BREAST_NATIVE_COMPARATOR_INTERPRETATION.md`.

## Required Upgrade For A Full Native-Task Benchmark

1. Use raw whole-transcriptome matrices rather than the 43-44 marker export for every cohort.
2. Specify a held-out ground truth for spatial-domain tasks (histology or expert domains), rather than coarse cell labels.
3. Run LIANA/COMMOT/CellChat with official resources filtered only by measured genes, retaining their reported interaction tables.
4. Run NicheNet with a prespecified receiver state and differential target-gene set.
5. Evaluate the ecological framework only on its own outputs: equilibrium recovery, transition calibration, basin stability and objective-specific perturbation ranking.

This boundary strengthens the manuscript because it avoids a category error: descriptive communication and spatial-domain tools should not be forced into an iterative-equilibrium ranking task they were not designed to solve.
