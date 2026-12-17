# Spatially grounded virtual agents reveal strategy-dependent tumour equilibria — analysis code

Analysis code for a spatial-transcriptomics study that treats each observed spatial
Companion code for a spatial-transcriptomics study that treats every observed spatial
unit as a **data-anchored virtual ecological agent** and asks how strategy
perturbations move the equilibrium of a spatial game, rather than only describing
tissue domains.
perturbations move the equilibrium of a spatial game. The reference state is the saved
terminal strategy assignment of a public section; interactions are estimated from
spatial adjacency; counterfactual strategy biases, initial-state perturbations and
structural nulls are then applied and compared.

The engine is an *equilibrium-analysis layer over spatial observation units*. It is
The engine is an **equilibrium-analysis layer over spatial observation units**. It is
not a molecular whole-cell simulator, not a single-cell classifier, not a causal
ligand–receptor model, and not a clinical response predictor. The interpretation
boundary is stated in the code, in the algorithm specification and in every results
document, because the honest limit of this method is the most useful thing about it.

---

## What this repository does reproduce
ligand-receptor model, and not a clinical response predictor. Those boundaries are
stated in the code, in `docs/ALGORITHM_SPECIFICATION.md`, in the pre-registration file
and in the paper, because the valid domain of the method is part of its result.

`config/datasets.json` points at `data/derived_inputs/`, which holds the two files
each experiment needs per dataset: observed spot coordinates and the Real-ST
iteration history that supplies the reference strategy assignments. That is
**4.8 MB**, so the main results reproduce from a clone alone — no Real-ST install,
no GEO downloads.
**Status:** the manuscript is under review. This repository contains the code, the
derived inputs and the pre-registered decision rules; the raw GEO matrices and the
manuscript text are not included (see *What is not here*).

Everything else (external-method triangulation with Squidpy, LIANA, CellChat, COMMOT,
STAGATE, and the organoid / longitudinal validation workflows) needs raw matrices and
extra environments. Those are documented, not required.
---

## Install
## Quickstart

```bash
conda env create -f environment.yml
conda activate realst-equilibrium
pip install -e .          # the package is not on PyPI
# 1. environment (Python >= 3.10)
conda env create -f environment.yml && conda activate realst-equilibrium
pip install -e .
# or: python -m venv .venv && . .venv/bin/activate && pip install -e . pytest

# 2. the guided tour (about 1-2 minutes, no download)
jupyter lab      # open tutorials/01_end_to_end_tutorial.ipynb

# 3. the test suite (16 tests, no data needed)
python -m pytest tests -q
```

`pyproject.toml` declares Python ≥ 3.10. The unit tests were also observed to pass on
Python 3.9.13, so that floor is conservative rather than a hard dependency — nothing
in the core path evaluates a PEP 604 union at runtime. Core dependencies are numpy,
pandas, scipy, matplotlib, openpyxl.
On a headless machine, step 2 is
`jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb`.

## Start here: tutorial
## What reproduces from a clone

Notebook `tutorials/01_end_to_end_tutorial.ipynb` walks through the whole core
analysis on the shipped data: load Breast A1, build the six-nearest-neighbour graph
and interaction matrix, run the 5% perturbation benchmark against the four controls,
and apply a strategy bias. It takes about one to two minutes and needs no download
beyond the repository. It was executed from top to bottom with the released code
(Python 3.10.11 / numpy 2.2.6 / pandas 2.3.3) before being committed, so the outputs in the
file are real.
`config/datasets.json` points at `data/derived_inputs/` (**4.8 MB**), which holds the two
files every experiment needs per dataset: observed spot coordinates and the Real-ST
iteration history that supplies the reference strategy assignments. Every table,
number and figure in the main analysis is produced from this directory alone — no
Real-ST installation and no GEO download.

```bash
jupyter lab            # or: jupyter notebook
# open tutorials/01_end_to_end_tutorial.ipynb
```
The repository ships:

On a headless machine: `jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb`.
- the interaction and update engine (`src/equilibrium_engine.py`);
- the six-run analysis, synthetic benchmark and statistical pairing (`run_*.py`);
- the three pre-registered stress tests and their decision rules;
- figure and summary scripts;
- an executed end-to-end tutorial (`tutorials/`) and 16 tests;
- documentation of the algorithm, data provenance and measured numerical drift (`docs/`).

## Run
## Key results a reader can reproduce

| Result | Value |
