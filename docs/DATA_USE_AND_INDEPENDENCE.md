# Data-use and Independence Matrix

This matrix records the inferential role of each data layer. It is intended to prevent spot counts, repeated seeds and related tissue sections from being mistaken for patient-level replication.

| Data layer | Examples in this study | Used to fit real-tissue interaction matrix? | Primary unit | Valid interpretation |
| --- | --- | --- | --- | --- |
| Reference-state inputs | Six spatial runs with coordinates, reduced expression inputs and saved Real-ST terminal labels | Yes, for the corresponding run | Tissue section/dataset; patient mapping only where confirmed by public metadata | Data-anchored spatial organisation and computational self-consistency |
| Counterfactual experiments | Strategy-bias traversal, hysteresis, stability, basin starts | Derived from fitted reference-state model | Run, seed or initial condition | Computational equilibrium behaviour, robustness and sensitivity |
| Structural nulls | Randomised neighbour edges with fixed out-degree (in-degree is not preserved), permuted strategy labels | Derived from the same fitted inputs | Matched computational run | Topology and strategy-identity dependence under the input contract; these carry the spatial-dependence claim |
| No-dynamics reference floor | Endpoint-static, no-interaction and no-spatial updating, which are numerically identical here | Derived from the same fitted inputs | Matched computational run | Recovery attainable with no counterfactual updating at all; not evidence about spatial structure |
| Synthetic benchmark | Planted layouts, noise levels and perturbation fractions | No | Matched layout/noise/seed condition | Capability and failure boundary, not biological validation |
| Spatial organoid benchmark | GSE307588 | No | Organoid sample/experimental panel | Controlled directional expression/spatial support only |
| PDO expression checks | GSE312713 and GSE261997 | No | Matched organoid replicate | Orthogonal module-level perturbation support, not spatial validation |
| Longitudinal expression audit | GSE326101 patient 0022 pre/post | No | One patient-level sample pair; barcodes not cell matched | Descriptive expression-level longitudinal check |
| Native external tools | Squidpy, STAGATE, LIANA, CellChat and COMMOT | No additional fitting of the ecological model | Section and method-specific output | Task-matched triangulation, not a universal performance ranking |

## Independence statement

The current project establishes section/dataset-level computational replication more strongly than patient-level biological replication. Breast A1/A2 and colorectal-family comparisons are treated as related public sections or datasets; they are not converted into a patient count without verified source metadata. Repeated seeds and initial conditions measure computational variability. The one-patient GSE326101 analysis is not used as powered clinical evidence.

## Circularity statement

The saved terminal labels are both the target of recovery and the source of the empirical neighbourhood interaction structure. Recovery therefore demonstrates stability and internal consistency of the specified model, not independent prediction of an unseen biological equilibrium. Independent validation would require held-out labels, prospective perturbation, or coordinate-linked pre/post spatial data not used to estimate the interaction matrix.

## Module-overlap statement

The strategy modules are expression-informed and may overlap genes used upstream in reference-label construction. Unless a gene-overlap audit and non-overlap/leave-one-module-out sensitivity analysis are supplied, module AUCs are reported as construct consistency rather than independent classification accuracy.
