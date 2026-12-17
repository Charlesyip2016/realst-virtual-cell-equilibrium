# Spatially grounded virtual agents reveal strategy-dependent tumour equilibria — analysis code

Companion code for a spatial-transcriptomics study that treats every observed spatial
unit as a **data-anchored virtual ecological agent** and asks how strategy
perturbations move the equilibrium of a spatial game. The reference state is the saved
terminal strategy assignment of a public section; interactions are estimated from
spatial adjacency; counterfactual strategy biases, initial-state perturbations and
structural nulls are then applied and compared.

The engine is an **equilibrium-analysis layer over spatial observation units**. It is
not a molecular whole-cell simulator, not a single-cell classifier, not a causal
ligand-receptor model, and not a clinical response predictor. Those boundaries are
stated in the code, in `docs/ALGORITHM_SPECIFICATION.md`, in the pre-registration file
and in the paper, because the valid domain of the method is part of its result.

**Status:** the manuscript is under review. This repository contains the code, the
derived inputs and the pre-registered decision rules; the raw GEO matrices and the
manuscript text are not included (see *What is not here*).

---

## Quickstart

```bash
# 1. environment (Python >= 3.10)
conda env create -f environment.yml && conda activate realst-equilibrium
pip install -e .
# or: python -m venv .venv && . .venv/bin/activate && pip install -e . pytest

# 2. the guided tour (about 1-2 minutes, no download)
jupyter lab      # open tutorials/01_end_to_end_tutorial.ipynb

# 3. the test suite (16 tests, no data needed)
python -m pytest tests -q
```

On a headless machine, step 2 is
`jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb`.

## What reproduces from a clone

`config/datasets.json` points at `data/derived_inputs/` (**4.8 MB**), which holds the two
files every experiment needs per dataset: observed spot coordinates and the Real-ST
iteration history that supplies the reference strategy assignments. Every table,
number and figure in the main analysis is produced from this directory alone — no
Real-ST installation and no GEO download.

The repository ships:

- the interaction and update engine (`src/equilibrium_engine.py`);
- the six-run analysis, synthetic benchmark and statistical pairing (`run_*.py`);
- the three pre-registered stress tests and their decision rules;
- figure and summary scripts;
- an executed end-to-end tutorial (`tutorials/`) and 16 tests;
- documentation of the algorithm, data provenance and measured numerical drift (`docs/`).

## Key results a reader can reproduce

| Result | Value |
|---|---|
| Spatial runs analysed | 6 runs = 5 independent sections, 24,260 agents (plus 12 planted synthetic ecologies) |
| Recovery after 5% label perturbation | 0.962 (spatial) vs 0.950 no-dynamics floor |
| Randomised edges, fixed neighbourhood size | 0.653 |
| Permuted strategy labels | 0.222 |
| Anchor removed (experiment A) | costs 0.500 recovery; every unit below the 0.950 floor |
| Anchor-free neighbourhood vs mean field (A) | +0.0996, neighbourhood higher in all six runs |
| Frozen cross-section matrix (B) | -0.0383 vs floor; above the floor in one section only, by +0.0005 |
| Same-task predictors (C) | spatial model wins overall (+0.1863; +0.1569 in the fair race) but loses on the corrupted subset (-0.320) and to returning the input unchanged (-0.054) |
| Composition-level basins per section | 2 to 4 over 36 initial states |
| Ascending vs descending paths | maximum target-fraction gaps 0.918 (CRC HD), 0.908 (Breast A1), 0.908 (independent colon HD) |

The pooled recovery values are means over the six runs; a single section can sit well
above or below them (Breast A1 keeps 0.911 under randomised edges, for example). The
tutorial prints the per-section values and says so.

## Install

```bash
conda env create -f environment.yml
conda activate realst-equilibrium
pip install -e .          # the package is not on PyPI
# or: python -m venv .venv && . .venv/bin/activate && pip install -e . pytest
pip install jupyterlab    # only for the tutorial
```

`pyproject.toml` declares Python >= 3.10. The unit tests were also observed to pass on
Python 3.9.13, so the floor is conservative rather than a hard dependency; the released
artefacts were produced and the tutorial was executed on Python 3.10.11 (numpy 2.2.6,
pandas 2.3.3, scipy 1.15.3, matplotlib 3.10.9). Core dependencies: numpy, pandas, scipy,
matplotlib, openpyxl. Optional workflows need more (`requirements-optional.txt`).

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
results/                         generated example outputs (supplementary experiments)
```

## Data contract

Each dataset needs:

1. a coordinate CSV indexed by observation ID with `x` and `y` columns;
2. a Real-ST iteration-history JSON whose last round supplies the terminal strategy
   labels used as the reference state.

The upstream step that produced those labels (a 43- or 44-marker expression panel and
a per-spot annotation) is **not** part of this analysis; the saved terminal assignment
is treated as a reference state, not as an independently observed biological
equilibrium. `docs/DATA_USE_AND_INDEPENDENCE.md` records which data uses were separated
(reference-label preparation, interaction estimation, computational controls, external
expression-level checks), and `docs/DATA_PROVENANCE.md` lists the GEO series each
optional workflow expects.

## Method in brief

- **Agents and graph.** Each observed spatial unit is an agent on a six-nearest-neighbour
  graph built from the observed coordinates.
- **Interactions.** Directed weights are log enrichment of neighbour strategy
  frequencies over global reference frequencies, with Laplace smoothing 0.5, row
  centring and clipping at +/-2.5.
- **Update.** Synchronous: each agent maximises starting-state memory (weight 0.6,
  applied once and held) + neighbourhood interaction utility (weight 0.5) + an explicit
  strategy bias, with deterministic tie handling (1e-7 preference for the current
  label). Updating stops at a fixed point, a detected cycle, or 40 rounds.
- **Perturbation grids.** Eight strategies x nine bias levels (-0.60 to +0.60); local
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
  lands below the floor, so recovery is a within-section self-consistency measure, not
  out-of-sample prediction.
- **C** scores the engine against five reimplemented same-task predictors. It wins on
  overall recovery, but every neighbour-vote baseline beats it on the 5% of agents whose
  labels were actually corrupted, and returning the corrupted input beats it when the
  target is the observed labelling. The engine's update is best response, and a
  synchronous multinomial Markov random field reproduces the anchor-free model
  label-for-label (540 of 540 runs), so the memory anchor is what distinguishes it from
  a standard spatial smoother.

With six paired units the smallest attainable two-sided Wilcoxon P is 0.03125 (0.0625
across the five independent sections), so every comparison is read as sign consistency
plus effect size, not as a precisely estimated effect.

## Run

```bash
python -m unittest discover -s tests -p "test_*.py"   # the 9 core tests, no data needed
python -m pytest tests -q                              # all 16, including 7 figure-layout assertions
python run_experiments.py                              # six spatial runs -> outputs/
python run_synthetic_benchmark.py                      # planted ecologies -> outputs/
python run_statistical_analysis.py                     # paired bootstrap + Wilcoxon
python run_supplementary_experiments.py --experiment A # anchor x coupling factorial
python run_supplementary_experiments.py --experiment B # cross-section transfer + leave-one-row
python run_supplementary_experiments.py --experiment C # same-task baselines
python run_supplementary_experiments.py --compare-repeats A   # two-process reproducibility control
python generate_data_rich_main_figures.py              # main figures 1-4
python generate_evidence_figures.py                    # supplementary figures S1-S3
```

Every script resolves `config/datasets.json` from the repository root, so it runs from
any working directory; outputs go to `outputs/` by default (git-ignored) and the
shipped example results of the stress tests are in `results/supplementary_experiments/`.

## Figures and tables

| Item | Producer |
|---|---|
| Main Figures 1-4 | `generate_data_rich_main_figures.py` |
| Supplementary Figures S1-S3 (spatial organisation, method flow, state transitions) | `generate_evidence_figures.py` |
| Supplementary Figure S4 (organoid benchmark) | `plot_organoid_validation.py` |
| Supplementary Figure S5 (patient-derived organoid) | `plot_pdo_expression_validation.py` |
| Supplementary Figure S6 (GSE326101 longitudinal audit) | `plot_gse326101_longitudinal_validation.py` |
| Supplementary Figure S7 (construct validity) | `plot_strategy_mechanism_validation.py` |
| Supplementary Figure S8 (full-transcriptome comparators) | `summarize_full_transcriptome_breast_comparators.py` |
| Supplementary Figure S9 (pre-locked communication axes) | `summarize_targeted_breast_communication.py` |
| Paired-inference tables | `run_statistical_analysis.py` |

## Reproducibility

Results are deterministic for a fixed numeric stack: two runs in one environment give
byte-identical result tables (all 186 rows x 14 columns of
`benchmark_equilibrium_recovery.csv` agree). They are **not** identical across
environments. A float32 interaction product plus a 1e-7 tie preference means near-ties
can flip when BLAS or its thread count changes: continuous metrics drift by roughly
1e-4 to 3e-4, round counts and convergence flags can change, and in one synthetic
comparison a two-sided P value crosses the 0.05 line. `docs/REPRODUCIBILITY.md` records
the measured drift, the likely mechanism and how to pin the environment; the caveat is
reproduced here because it affects how the synthetic boundary should be quoted.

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

## What is not here

The manuscript text, the submission package, the per-spot expression matrices and the
raw GEO files. Publishing the manuscript in a public repository is the author's
disclosure decision, not a packaging default.

## Citation and licence

If you use this code, cite the software (`CITATION.cff`) and the associated manuscript.
`CITATION.cff` carries placeholders for the repository URL and release date; they are
filled when the repository is created. Released under the MIT licence.

## Contact

Zheng Ye, Guangzhou University — charles_ye@126.com. For bugs, please open an issue with
your operating system and the output of `python -c "import numpy, pandas, scipy, matplotlib; print(numpy.__version__, pandas.__version__, scipy.__version__, matplotlib.__version__)"`.
