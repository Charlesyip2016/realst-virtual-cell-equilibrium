# Data provenance

What this study consumed, where it came from, and what you need to supply to
reproduce each layer. Nothing in this file asserts an accession-to-study mapping
beyond what the local download tree records; confirm each against the live
repository entry before citing.

## Layer 1 — in the repository (no downloads needed)

`data/derived_inputs/<dataset>/` holds the two files the equilibrium engine reads
per dataset:

| file | content |
|---|---|
| `coordinates.csv` | spot identifier plus `x`, `y` in image-pixel space |
| `iteration_history.json` | Real-ST per-round assignments; round 0 gives the starting state, the last round gives the reference strategy labels |

`Real-ST` is the upstream real-data workflow that produced these files: each public h5ad was
reduced to a 44-marker expression matrix with a per-spot cell-type annotation, and an earlier
spatial-game run over those inputs recorded the per-round assignments shipped here. That workflow
is not part of this repository, and none of its steps - marker selection, cell-type annotation, or
the derivation of strategy labels from them - are re-derived or independently audited by the
analyses in it. The recovery metrics therefore score agreement with a reference state supplied by
the same source that informs the interaction matrix; see `docs/ALGORITHM_SPECIFICATION.md` section 1.

Six datasets, 4.8 MB total:

| dataset | source group | role |
|---|---|---|
| `breast_visium_a1` | breast | main biological run |
| `breast_visium_a2` | breast | external biological reproduction |
| `prostate_h5ad` | prostate | main biological run |
| `colorectal_h5ad` | colorectal | main biological run |
| `colorectal_visium_hd_public` | colorectal | technical reproduction (excluded from primary claims) |
| `colon_visium_hd_fresh_frozen_public` | colorectal | external biological reproduction |

`run_experiments.py`, `run_synthetic_benchmark.py`, `run_statistical_analysis.py` and
both figure generators run entirely from this layer.

## Layer 2 — not shipped, needed only for the optional workflows

Raw expression matrices are addressed as `../real_st_runs/...` (a directory beside
this repository). They are produced by Real-ST from public spatial data and are too
large and too derived to publish here.

Local GEO downloads observed during development, by accession:

| accession | local size | used in the reported analyses? |
|---|---|---|
| `GSE307588` | ~90 MB, 76 files | yes — controlled organoid perturbation benchmark (`run_organoid_validation.py`) |
| `GSE312713` | 2.4 MB, 1 file | yes — patient-derived organoid CLDN1 knockdown (`run_organoid_expression_validation.py`) |
| `GSE261997` | 744 KB, 1 file | yes — CLDN1 antibody-treated cholangiocarcinoid organoids |
| `GSE326101` | 12 MB, 2 files | yes — patient 0022 pre/post longitudinal **expression** audit; the deposited files carry no spot-position table, so this is not spatial longitudinal validation |
| `GSE185022` | 441 MB, 29 files | **no** — acquired as a candidate mechanism benchmark and never analysed; retained here so the absence is visible rather than implied |

All of it is public, de-identified, previously published data. No new human
participants, tissue samples or sequence data were generated, so ethics approval and
informed consent were not applicable to this analysis.

## Layer 3 — external tools and their own prerequisites

| workflow | script | needs |
|---|---|---|
| Squidpy neighbourhood enrichment | `run_squidpy_strategy_neighborhood_validation.py` | `squidpy`, coordinates + labels only |
| STAGATE / LIANA on full transcriptomes | `run_full_transcriptome_breast_comparators.py` | `torch`, breast A1/A2 raw matrices, LIANA `compute_bias` workaround (upstream `data_to_seurat()` breaks on `bdata$J` column names starting with a digit) |
| CellChat | `run_cellchat_targeted_breast.R` | R ≥ 4.3, `CellChat` |
| COMMOT | `run_commot_targeted_breast.py` | a separate Python 3.10 environment |
| Targeted communication inputs | `prepare_targeted_breast_communication_inputs.py` | layer 2 matrices |

These are task-matched triangulation checks, not a shared performance benchmark —
each is evaluated on an axis it can actually address. See
`docs/EXTERNAL_METHOD_AUDIT.md`.

## Reproduction boundary

The reference strategy labels are both the recovery target and the source of the
estimated interaction matrix. The experiments therefore demonstrate self-consistency
and perturbation robustness of a specified model, **not** out-of-sample prediction of
an unseen biological equilibrium. Any claim of independent prediction would need
held-out labels, prospective perturbation, or coordinate-linked pre/post spatial data
that was not used to fit the interaction matrix.
