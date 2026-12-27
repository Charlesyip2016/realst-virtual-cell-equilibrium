# Spatially grounded virtual agents reveal strategy-dependent tumour equilibria — analysis code

**Authors:** Jimin Yang<sup>1,2,\*</sup>, Zhongcheng Xie<sup>1,2</sup>, Zheng Ye<sup>3</sup>  
**Correspondence:** Jimin Yang, jimiyoung@wchscu.edu.cn

<sup>1</sup> Department of Otolaryngology, Head and Neck Surgery, West China Hospital, Sichuan University, 37 Guo Xue Lane, Chengdu 610064, Sichuan Province, China  
<sup>2</sup> Department of Anatomy, Hengyang Medical School, University of South China, Hengyang 421001, Hunan Province, China  
<sup>3</sup> Guangzhou University, Guangzhou, Guangdong, China

ORCID: Jimin Yang 0000-0003-0484-6639; Zhongcheng Xie 0000-0001-9070-9088.

---

Companion analysis code for a spatial-transcriptomics study that treats every observed
spatial unit as a **data-anchored virtual ecological agent** and asks how strategy
perturbations move the equilibrium of a spatial game. The reference state is the saved
terminal strategy assignment of a public section; interactions are estimated from
spatial adjacency; counterfactual strategy biases, initial-state perturbations and
structural nulls are then applied and compared.

The engine is an **equilibrium-analysis layer over spatial observation units**. It is
not a molecular whole-cell simulator, not a single-cell classifier, not a causal
ligand-receptor model, and not a clinical response predictor. Those boundaries are
stated in the code, in `docs/ALGORITHM_SPECIFICATION.md`, in the pre-registration file
and in the paper, because the valid domain of the method is part of its result.

This repository is the public, reproducible core of the study: the interaction and
update engine, every script that produces the main tables and figures, the derived
inputs for the six spatial runs (about 4.8 MB), the 40 machine-readable source-data
CSVs behind the article's Source Data workbook (`source_data/`), an executed
end-to-end tutorial notebook, 16 tests, and the pre-registered decision rules. The raw GEO matrices and the
manuscript text are not redistributed here; see **What is not here**.

---

## Contents

- [Quickstart](#quickstart)
- [What reproduces from a clone](#what-reproduces-from-a-clone)
- [Repository layout](#repository-layout)
- [Data contract and data dictionary](#data-contract-and-data-dictionary)
- [Method in brief](#method-in-brief)
- [Controls, nulls and pre-registered stress tests](#controls-nulls-and-pre-registered-stress-tests)
- [Run the analysis step by step](#run-the-analysis-step-by-step)
- [Figures and tables](#figures-and-tables)
- [Source data](#source-data)
- [Key results a reader can reproduce](#key-results-a-reader-can-reproduce)
- [Reproducibility and numerical drift](#reproducibility-and-numerical-drift)
- [Interpreting the numbers: boundaries](#interpreting-the-numbers-boundaries)
- [Optional external workflows](#optional-external-workflows)
- [What is not here](#what-is-not-here)
- [Authors and affiliations](#authors-and-affiliations)
- [Author contributions](#author-contributions)
- [Citation and licence](#citation-and-licence)
- [Contact](#contact)

## Quickstart

```bash
# 1. environment (Python >= 3.10)
conda env create -f environment.yml && conda activate realst-equilibrium
pip install -e .
# or: python -m venv .venv && . .venv/bin/activate && pip install -e . pytest

# 2. the guided tour (about 1-2 minutes, no download)
jupyter lab                       # open tutorials/01_end_to_end_tutorial.ipynb

# 3. the test suite (16 tests, no data needed)
python -m pytest tests -q
```

On a headless machine, the tutorial is

```bash
jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb
```

The package is not on PyPI; `pip install -e .` installs it from the checkout.
`pyproject.toml` declares Python >= 3.10. The unit tests were also observed to pass on
Python 3.9.13, so the floor is conservative rather than a hard dependency; the released
artefacts were produced and the tutorial was executed on Python 3.10.11 (numpy 2.2.6,
pandas 2.3.3, scipy 1.15.3, matplotlib 3.10.9). Core dependencies: numpy, pandas,
scipy, matplotlib, openpyxl. Optional workflows need more (`requirements-optional.txt`).

## What reproduces from a clone

`config/datasets.json` points at `data/derived_inputs/` (**5,080,234 bytes**, about
4.8 MB), which holds the two files every experiment needs per dataset: observed spot
coordinates and the Real-ST iteration history that supplies the reference strategy
assignments. Every table, number and figure in the main analysis is produced from this
directory alone — no Real-ST installation and no GEO download.

| Run directory (`data/derived_inputs/…`) | Label in the paper | Spatial units | Input role |
|---|---|---:|---|
| `breast_visium_a1` | Breast A1 | 3,798 | main biological input |
| `breast_visium_a2` | Breast A2 | 3,987 | external biological input |
| `prostate_h5ad` | Prostate | 6,660 | main biological input |
| `colorectal_h5ad` | CRC HD | 2,246 | main biological input |
| `colorectal_visium_hd_public` | CRC HD (technical reproduction) | 2,246 | same section as `colorectal_h5ad`, retained as a technical audit only |
| `colon_visium_hd_fresh_frozen_public` | independent colon HD | 7,569 | external biological input |

The six directories hold 26,506 rows in total because the colorectal section appears
twice under its two accessions. Five non-technical sections cover 24,260 distinct
agents; the duplicated colorectal assignment was excluded from biological replication
summaries. There are also 12 planted synthetic ecologies, generated in code rather than
shipped as files (four layouts × three equilibrium-noise levels, five seeds).

The repository ships:

- the interaction and update engine (`src/equilibrium_engine.py`);
- the six-run analysis, synthetic benchmark and statistical pairing (`run_*.py`);
- the 40 source-data CSVs behind the article's Source Data workbook (`source_data/`);
- the three pre-registered stress tests and their decision rules;
- figure and summary scripts;
- an executed end-to-end tutorial (`tutorials/`) and 16 tests;
- documentation of the algorithm, data provenance and measured numerical drift (`docs/`).

## Repository layout

```
src/equilibrium_engine.py        the engine: k-NN graph, interaction estimator, update loop
virtual_cell_equilibrium/        thin compatibility package (same public API)
config/datasets.json             every run parameter: k, weights, seeds, dose and basin grids
data/derived_inputs/             coordinates + iteration history for the six runs
tutorials/                       executable end-to-end notebook and its README (start here)
tests/                           engine, statistics and benchmark unit tests
run_experiments.py               six spatial runs: benchmark, dose, stability, basins, hysteresis
run_synthetic_benchmark.py       four layouts x three noise levels x four perturbation levels
run_statistical_analysis.py      paired mean differences, bootstrap CIs, Wilcoxon tests
run_supplementary_experiments.py pre-registered stress tests A (anchor x coupling),
                                 B (cross-section transfer, leave-one-row), C (same-task baselines)
figure_style.py                  one font ladder and panel-letter rule for every figure
generate_*.py, plot_*.py         figure construction
summarize_*.py, verify_*.py      cross-run summaries; ablation identity checks
docs/                            algorithm specification, data provenance, reproducibility,
                                 pre-registration, external-method audit, reuse guide
results/                         example outputs of the supplementary stress tests
source_data/                     the 40 CSV tables behind the article's Source Data workbook
```

## Data contract and data dictionary

Each dataset directory contains exactly two files.

### `coordinates.csv`

A UTF-8 CSV whose first column is the observation identifier and whose remaining
columns are the spatial coordinates `x` and `y`:

```csv
,x,y
AAACAAGTATCTCCCA-1,17428.0,15937.0
...
```

Each row is one spatial observation unit: a multicellular Visium spot, a coarse
annotated spatial observation, or an aggregated Visium HD pseudo-spot (see the paper's
data contract). Spot counts are not treated as patient counts.

### `iteration_history.json`

A JSON list of round objects. Each round has:

| Key | Meaning |
|---|---|
| `round` | zero-based round index |
| `assignments` | mapping from observation identifier to one of the eight strategy names |
| `change_fraction` | fraction of assignments that changed in that round |

The **last** round supplies the terminal reference strategy assignment used throughout
the analysis. The eight strategies are `attack`, `dormant`, `invade`, `neutral`,
`proliferate`, `resist`, `support` and `suppress`.

The upstream step that produced those labels (a 43- or 44-marker expression panel and a
per-spot annotation) is **not** part of this analysis; the saved terminal assignment is
treated as a reference state, not as an independently observed biological equilibrium.
`docs/DATA_USE_AND_INDEPENDENCE.md` records which data uses were separated
(reference-label preparation, interaction estimation, computational controls, external
expression-level checks), and `docs/DATA_PROVENANCE.md` lists the GEO series each
optional workflow expects.

### `config/datasets.json`

The single source for every run parameter. Its non-dataset fields are:

| Key | Value |
|---|---|
| `default_k` | 6 (six-nearest-neighbour graph) |
| `memory_weight` | 0.6 (starting-state anchor) |
| `interaction_weight` | 0.5 (neighbourhood interaction term) |
| `k_sensitivity` | `[4, 6, 8, 12]` |
| `doses` | `[-0.6, -0.45, -0.3, -0.15, 0.0, 0.15, 0.3, 0.45, 0.6]` |
| `max_rounds` | 40 |
| `basin_perturbation_fractions` | `[0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]` |
| `basin_seeds` | `[11, 23, 37, 53, 71]` |
| `stability_fraction` | 0.05 |
| `stability_seeds` | `[101, 211, 307, 401, 503]` |

The `datasets` array maps each run name to its `coordinates` and `history` paths, a
`source_group`, and a `replication_type` (`main_biological`, `external_biological` or
`technical_reproduction`). The paired recovery benchmark uses its own pre-registered
seed stream (`7, 17, 29, 43, 61`), separate from the stability seeds.

## Method in brief

- **Agents and graph.** Each observed spatial unit is an agent on a six-nearest-neighbour
  graph built from the observed coordinates.
- **Interactions.** Directed weights are log enrichment of neighbour strategy
  frequencies over global reference frequencies, with Laplace smoothing 0.5, row
  centring and clipping at ±2.5.
- **Update.** Synchronous: each agent maximises starting-state memory (weight 0.6,
  applied once and held) + neighbourhood interaction utility (weight 0.5) + an explicit
  strategy bias, with deterministic tie handling (1e-7 preference for the current
  label). Updating stops at a fixed point, a detected cycle, or 40 rounds.
- **Perturbation grids.** Eight strategies × nine bias levels (−0.60 to +0.60); local
  stability at 5% label loss over five seeds; basins over 36 initial conditions; dose
  traversal in both directions for hysteresis. Every constant is in
  `config/datasets.json` and in `docs/ALGORITHM_SPECIFICATION.md` (Algorithm 1).

## Controls, nulls and pre-registered stress tests

The spatial-dependence claim rests on two structural nulls: randomised neighbour edges
(fixed out-degree; in-degree is not preserved) and permuted strategy labels.

Three further arms — endpoint-static, no-interaction and mean-field updating — collapse
to a single **no-dynamics reference floor** at the anchor weight used: with the
neighbourhood term removed, or replaced by a spatially uniform mean field, the anchor is
the only agent-varying component of utility, so argmax returns the perturbed label.
The identity-map explanation holds in four of six runs strictly; in the two colorectal
HD runs the mean-field spread (0.60) slightly exceeds the anchor and 16 of 2,246 agents
move, but the labels restored equal the labels displaced and exact recovery is
unchanged. `verify_ablation_degeneracy.py` and `verify_ablation_per_seed.py` reproduce
that arithmetic.

Because those arms measure only whether labels are restored at all, three stress tests
were specified in advance (`docs/PREREGISTRATION_SUPPLEMENTARY_EXPERIMENTS.md`):

- **A** removes the anchor and crosses it with coupling. At anchor 0 the neighbourhood
  term beats a spatially uniform composition in all six runs (+0.0996), which shows the
  spatial term is not redundant with global prevalence. The same factorial shows that
  the **anchor, not the update, carries the reported 0.962**: removing it costs 0.500
  and puts every run below the floor.
- **B** freezes the matrix estimated on one section and applies it to another. Transfer
  lands below the floor (−0.0383; above it in one independent section only, by
  +0.0005), so recovery is a within-section self-consistency measure, not out-of-sample
  prediction.
- **C** scores the engine against five reimplemented same-task predictors. It wins on
  overall recovery (+0.1863; +0.1569 in the fair race), but every neighbour-vote baseline
  beats it on the 5% of agents whose labels were actually corrupted (−0.320), and
  returning the corrupted input beats it when the target is the observed labelling
  (−0.054). The engine's update is best response, and a synchronous multinomial Markov
  random field reproduces the anchor-free model label-for-label (540 of 540 runs), so
  the memory anchor is what distinguishes it from a standard spatial smoother.

With six paired units (five independent sections) the smallest attainable two-sided
Wilcoxon P is 0.03125 (0.0625 across the five independent sections), so every comparison
is read as sign consistency plus effect size, not as a precisely estimated effect.
Scripts, per-unit rows and example outputs are in `results/supplementary_experiments/`.

## Run the analysis step by step

```bash
# quick smoke test on one dataset (all optional flags are documented in --help)
python run_experiments.py --max-datasets 1

# the full six-run analysis: dose response, 5% stability, basins, hysteresis -> outputs/
python run_experiments.py
python run_synthetic_benchmark.py                    # planted ecologies -> outputs/
python run_statistical_analysis.py                   # paired bootstrap + Wilcoxon

# pre-registered stress tests
python run_supplementary_experiments.py --experiment A   # anchor x coupling factorial
python run_supplementary_experiments.py --experiment B   # cross-section transfer + leave-one-row
python run_supplementary_experiments.py --experiment C   # same-task baselines
python run_supplementary_experiments.py --compare-repeats A   # two-process reproducibility

# figures
python generate_data_rich_main_figures.py            # main figures 1-4
python generate_evidence_figures.py                  # supplementary figures S1-S3
```

Outputs go to `outputs/` by default (git-ignored); the shipped example results of the
stress tests are in `results/supplementary_experiments/`. Every script resolves
`config/datasets.json` from the repository root, so it runs from any working directory.

Core tables written by `run_experiments.py` include
`outputs/tables/strategy_dose_response_summary.csv`,
`equilibrium_stability.csv`, `equilibrium_basin_summary.csv`,
`dose_hysteresis_summary.csv`, `benchmark_equilibrium_recovery.csv`,
`cross_cohort_strategy_rank_concordance.csv` and `statistical_inference_summary.csv`;
`run_synthetic_benchmark.py` writes
`outputs/synthetic_benchmark/synthetic_equilibrium_recovery_summary.csv`.

## Figures and tables

| Item | Producer |
|---|---|
| Main Figures 1–4 | `generate_data_rich_main_figures.py` |
| Supplementary Figures S1–S3 (spatial organisation, method flow, state transitions) | `generate_evidence_figures.py` |
| Supplementary Figure S4 (organoid benchmark) | `plot_organoid_validation.py` |
| Supplementary Figure S5 (patient-derived organoid) | `plot_pdo_expression_validation.py` |
| Supplementary Figure S6 (GSE326101 longitudinal audit) | `plot_gse326101_longitudinal_validation.py` |
| Supplementary Figure S7 (construct validity) | `plot_strategy_mechanism_validation.py` |
| Supplementary Figure S8 (full-transcriptome comparators) | `summarize_full_transcriptome_breast_comparators.py` |
| Supplementary Figure S9 (pre-locked communication axes) | `summarize_targeted_breast_communication.py` |
| Paired-inference tables | `run_statistical_analysis.py` |

The main figures and their source tables are also in the article's Source Data
workbook; this repository contains the scripts that generate them.

## Source data

`source_data/` mirrors the 40 CSV tables behind the article's Source Data workbook
(figure source tables, per-seed ablation checks, dose/stability/basin/hysteresis
summaries, paired statistical inference, cross-cohort concordance, the synthetic
benchmark summary, organoid and longitudinal module tables, Squidpy and
construct-validity tables, full-transcriptome comparator tables and targeted
communication summaries). Files are named after their workbook sheets; the workbook
itself is part of the submission package.

## Key results a reader can reproduce

| Result | Value |
|---|---|
| Spatial runs analysed | 6 runs = 5 independent sections, 24,260 agents (plus 12 planted synthetic ecologies) |
| Recovery after 5% label perturbation | 0.962 (spatial) vs 0.950 no-dynamics floor |
| Randomised edges, fixed neighbourhood size | 0.653 |
| Permuted strategy labels | 0.222 |
| Anchor removed (experiment A) | costs 0.500 recovery; every unit below the 0.950 floor |
| Anchor-free neighbourhood vs mean field (A) | +0.0996, neighbourhood higher in all six runs |
| Frozen cross-section matrix (B) | −0.0383 vs floor; above the floor in one section only, by +0.0005 |
| Same-task predictors (C) | spatial model wins overall (+0.1863; +0.1569 in the fair race) but loses on the corrupted subset (−0.320) and to returning the input unchanged (−0.054) |
| Composition-level basins per section | 2 to 4 over 36 initial states |
| Ascending vs descending paths | maximum target-fraction gaps 0.918 (CRC HD), 0.908 (Breast A1), 0.908 (independent colon HD) |

The pooled recovery values are means over the six runs; a single section can sit well
above or below them (Breast A1 keeps 0.911 under randomised edges, for example). The
tutorial prints the per-section values and says so.

## Reproducibility and numerical drift

Results are deterministic for a fixed numeric stack: two runs in one environment give
byte-identical result tables (all 186 rows × 14 columns of
`benchmark_equilibrium_recovery.csv` agree). They are **not** identical across
environments. A float32 interaction product plus a 1e-7 tie preference means near-ties
can flip when BLAS or its thread count changes: continuous metrics drift by roughly
1e-4 to 3e-4, round counts and convergence flags can change, and in one synthetic
comparison a two-sided P value crosses the 0.05 line. `docs/REPRODUCIBILITY.md` records
the measured drift, the likely mechanism and how to pin the environment; the caveat is
repeated here because it affects how the synthetic boundary should be quoted.

## Interpreting the numbers: boundaries

- **Recovery is self-consistency, not prediction.** Reference labels define the empirical
  interaction structure, so the perturbation experiment measures whether the fitted
  dynamics return to their own starting state on the section they were estimated from.
  Experiment B shows a matrix from another section does not exceed the no-dynamics
  floor.
- **The anchor carries the recovery.** The anchor-free factorial (A) is the honest way
  to read the headline number; the neighbourhood term is real but modest.
- **Simple baselines win where inference matters.** On corrupted spots, neighbour votes
  beat the model; copying the corrupted input beats it in the fair race. The model's
  advantage is reproducing the state its own dynamics define, not denoising labels.
- **Small n.** Six units (five independent sections) bound the attainable P value; no
  stress-test contrast reaches P < 0.05 on independent material.
- **Model parameters are not doses.** Strategy biases are numerical perturbations, not
  calibrated drug concentrations.
- **Spots are not patients.** The agents are spatial observation units (a multicellular
  spot, a coarse annotated observation, or an aggregated HD pseudo-spot); spot counts
  are not treated as patient counts.
- **Shared-input limitation.** The strategy modules and the reference labels come from
  the same expression panel: all 41 distinct module genes lie on the 44-marker panel
  (40 of 41 on the 43-marker colorectal panel), so module scores are consistency checks
  on label construction, not independent validation. External organoid and single-pair
  expression checks are directionally compatible but are not spatial validation.

## Optional external workflows

The external-method and validation scripts (Squidpy, LIANA, CellChat, COMMOT, STAGATE,
organoid and longitudinal checks) need the raw matrices and extra environments
(`requirements-optional.txt`). They address raw inputs as `../real_st_runs/...`, i.e. a
directory **beside** this repository, because that is how the development tree was laid
out; place the checkout accordingly or adjust the `PROJECT` constant at the top of each
script:

```
workdir/
├── realst-virtual-cell-equilibrium/     this repository
└── real_st_runs/                        raw h5ad / 10x outputs, not shipped
```

`docs/DATA_PROVENANCE.md` lists which GEO series each workflow expects, and
`docs/EXTERNAL_METHOD_AUDIT.md` records what each comparator was and was not used for.
None of these optional workflows is needed to reproduce the main tables.

## What is not here

The manuscript text, the submission package (including the Source Data workbook xlsx),
the per-spot expression matrices and the raw GEO files. Publishing the manuscript in a public repository is the author's
disclosure decision, not a packaging default. The derived inputs in
`data/derived_inputs/` are redistributed with the code so that the analysis reproduces
from a clone; they contain observed coordinates and saved terminal strategy assignments
only.

## Authors and affiliations

Jimin Yang<sup>1,2,\*</sup>, Zhongcheng Xie<sup>1,2</sup>, Zheng Ye<sup>3</sup>

1. Department of Otolaryngology, Head and Neck Surgery, West China Hospital, Sichuan
   University, 37 Guo Xue Lane, Chengdu 610064, Sichuan Province, China
2. Department of Anatomy, Hengyang Medical School, University of South China,
   Hengyang 421001, Hunan Province, China
3. Guangzhou University, Guangzhou, Guangdong, China

\* Corresponding author: Jimin Yang — jimiyoung@wchscu.edu.cn

ORCID: Jimin Yang [0000-0003-0484-6639](https://orcid.org/0000-0003-0484-6639);
Zhongcheng Xie [0000-0001-9070-9088](https://orcid.org/0000-0001-9070-9088).

## Author contributions

J.Y. and Z.X. conceived the study, guided and supervised its implementation, and
revised the manuscript. Z.Y. designed and implemented the computational framework,
performed the analyses, interpreted the results, prepared the figures and tables, and
wrote the first draft. All authors approved the final manuscript.

## Citation and licence

If you use this code, cite the software (`CITATION.cff`) and the associated manuscript.
A minimal software citation:

```text
Yang, J., Xie, Z. & Ye, Z. Spatially grounded virtual agents reveal
strategy-dependent tumour equilibria — analysis code (Version 0.1.0).
https://github.com/Charlesyip2016/realst-virtual-cell-equilibrium
```

The article citation will be completed with the DOI once the manuscript is published.
Released under the MIT licence (`LICENSE`).

## Contact

Corresponding author: Jimin Yang, jimiyoung@wchscu.edu.cn (Department of Otolaryngology,
Head and Neck Surgery, West China Hospital, Sichuan University, Chengdu, China).

For bugs or reproducibility questions, please open an issue and include the output of:

```bash
python -c "import numpy, pandas, scipy, matplotlib; print(numpy.__version__, pandas.__version__, scipy.__version__, matplotlib.__version__)"
```
