# Spatially grounded virtual agents reveal strategy-dependent tumour equilibria — analysis code

Analysis code for a spatial-transcriptomics study that treats each observed spatial
unit as a **data-anchored virtual ecological agent** and asks how strategy
perturbations move the equilibrium of a spatial game, rather than only describing
tissue domains.

The engine is an *equilibrium-analysis layer over spatial observation units*. It is
not a molecular whole-cell simulator, not a single-cell classifier, not a causal
ligand–receptor model, and not a clinical response predictor. The interpretation
boundary is stated in the code, in the algorithm specification and in every results
document, because the honest limit of this method is the most useful thing about it.

---

## What this repository does reproduce

`config/datasets.json` points at `data/derived_inputs/`, which holds the two files
each experiment needs per dataset: observed spot coordinates and the Real-ST
iteration history that supplies the reference strategy assignments. That is
**4.8 MB**, so the main results reproduce from a clone alone — no Real-ST install,
no GEO downloads.

Everything else (external-method triangulation with Squidpy, LIANA, CellChat, COMMOT,
STAGATE, and the organoid / longitudinal validation workflows) needs raw matrices and
extra environments. Those are documented, not required.

## Install

```bash
conda env create -f environment.yml
conda activate realst-equilibrium
pip install -e .          # the package is not on PyPI
# or: python -m venv .venv && . .venv/bin/activate && pip install -e . pytest
```

`pyproject.toml` declares Python ≥ 3.10. The unit tests were also observed to pass on
Python 3.9.13, so that floor is conservative rather than a hard dependency — nothing
in the core path evaluates a PEP 604 union at runtime. Core dependencies are numpy,
pandas, scipy, matplotlib, openpyxl.

## Start here: tutorial

Notebook `tutorials/01_end_to_end_tutorial.ipynb` walks through the whole core
analysis on the shipped data: load Breast A1, build the six-nearest-neighbour graph
and interaction matrix, run the 5% perturbation benchmark against the four controls,
and apply a strategy bias. It takes about one to two minutes and needs no download
beyond the repository. It was executed from top to bottom with the released code
(Python 3.10.11 / numpy 2.2.6 / pandas 2.3.3) before being committed, so the outputs in the
file are real.

```bash
jupyter lab            # or: jupyter notebook
# open tutorials/01_end_to_end_tutorial.ipynb
```

On a headless machine: `jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb`.

## Run

```bash
python -m unittest discover -s tests -p "test_*.py"   # the 9 core tests, no data needed
python -m pytest tests -q                              # all 16, including the 7 figure-layout assertions
python run_synthetic_benchmark.py                      # planted-equilibrium benchmark
python run_experiments.py                              # six spatial runs -> outputs/
python run_statistical_analysis.py                     # paired bootstrap + Wilcoxon
python generate_data_rich_main_figures.py              # main figures
python generate_evidence_figures.py                    # supplementary figures
```

`run_experiments.py` resolves `config/datasets.json` relative to the repository root,
so it runs from any working directory.

## Layout

```
src/equilibrium_engine.py        the engine: graph, interaction estimator, update loop
virtual_cell_equilibrium/        thin compatibility package
config/datasets.json             all run parameters (k, weights, seeds, grids)
data/derived_inputs/             coordinates + iteration history for the six runs
tutorials/                       executable end-to-end notebook (start here)
tests/                           engine, statistics and benchmark unit tests
run_*.py                         analysis entry points
figure_style.py                  one font ladder + panel-letter rule for every figure
generate_*.py, plot_*.py         figure construction
summarize_*.py, verify_*.py      cross-run summaries and the ablation identity checks
docs/                            methods, algorithm specification, data provenance
```

## Repository layout assumption for the optional workflows

The external-method and validation scripts address raw matrices as
`../real_st_runs/...`, i.e. a directory **beside** this repository, because that is
how the development tree was laid out and rewriting those paths would mean editing
research code for packaging convenience. If you want to run them, either place the
checkout accordingly or adjust the `PROJECT` constant at the top of each script:

```
workdir/
├── realst-virtual-cell-equilibrium/     this repository
└── real_st_runs/                        raw h5ad / 10x outputs, not shipped
```

`docs/DATA_PROVENANCE.md` lists which GEO series each workflow expects.

## The disclosed limitations you should know before citing

Three control arms — endpoint-static, no-interaction and mean-field — behave as a
single no-dynamics reference floor at the memory weight used, not as three
independent confirmations. The identity-map explanation covers **four of the six**
runs: at an anchor of 0.6 the mean-field term's spread stays below it in four units,
while in the two colorectal HD runs the spread (0.60) exceeds the anchor and a
handful of agents do move, yet exact recovery still equals the floor because the
labels restored and the labels displaced cancel. `verify_ablation_degeneracy.py`
and `verify_ablation_per_seed.py` reproduce that arithmetic directly.

That gap is now closed rather than merely conceded. `run_supplementary_experiments.py
--experiment A` removes the anchor and crosses it with coupling, which separates
mean-field from neighbourhood-mediated interaction: at anchor 0 the neighbourhood
term beats a spatially uniform composition in all six runs (+0.0996). The same
factorial also shows that the **anchor, not the update, carries the reported 0.962**
— removing it costs 0.500 of recovery and puts every run below the 0.950 floor.

Two further results in the same script bound how the recovery number may be read:

* `--experiment B` freezes the interaction matrix estimated on one section and uses
  it to restore another. Transfer lands **below** the no-dynamics floor (-0.0383),
  so recovery is a within-section self-consistency measure, not out-of-sample
  prediction.
* `--experiment C` scores the engine against five reimplemented same-task
  predictors. It wins on overall recovery, but on the 5% of agents whose labels were
  actually destroyed every neighbour-vote baseline beats it, and simply returning
  the corrupted input beats it whenever the target is the observed labelling rather
  than the model's own fixed point.

The spatial-dependence claim rests on the two structural nulls instead: randomised
neighbour edges (fixed out-degree, in-degree **not** preserved) and permuted strategy
labels.

## Reproducing the stress tests

```bash
python run_supplementary_experiments.py --experiment A   # anchor x coupling factorial
python run_supplementary_experiments.py --experiment B   # cross-section transfer + leave-one-row
python run_supplementary_experiments.py --experiment C   # same-task baselines
python run_supplementary_experiments.py --compare-repeats A   # two-process sign/value control
```

The decision rules were written down before any of these numbers existed and are
shipped as `docs/PREREGISTRATION_SUPPLEMENTARY_EXPERIMENTS.md`. Per-unit rows and
generated reports land in `results/supplementary_experiments/`. With six independent
units the smallest attainable two-sided Wilcoxon P is 0.03125, so these comparisons
are read as sign consistency plus effect size, not as precisely estimated effects.

## Reproducibility caveat worth reading first

Results are deterministic for a fixed numeric stack — two runs in one environment are
byte-identical — but they are **not** identical across environments. A float32
interaction product plus a `1e-7` tie preference means near-ties can flip when BLAS or
its thread count changes, which moves round counts and, in one synthetic comparison,
a two-sided P value across the 0.05 line. `docs/REPRODUCIBILITY.md` records the
measured drift, the likely mechanism and how to pin your environment.

## Not included

The manuscript text, the submission package and the raw GEO matrices. Publishing the
manuscript in a public repository is the author's disclosure decision, not a packaging
default.

## Citation, licence, contact

If you use this code, please cite both the software (`CITATION.cff`) and the paper.
Released under the MIT licence. Corresponding author: Zheng Ye, Guangzhou University.
