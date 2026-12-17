# Tutorials

`01_end_to_end_tutorial.ipynb` is the guided entry point. It runs the core analysis
on the data shipped in `data/derived_inputs/` (about 4.8 MB, no GEO download):

1. load Breast A1 (3,798 spatial units, eight strategies);
2. build the six-nearest-neighbour graph and the 8 x 8 interaction matrix;
3. run the 5% perturbation benchmark against the spatial, no-spatial, static,
   randomised-edge and permuted-label arms;
4. apply a strategy bias and read the terminal composition;
5. point to the scripts and docs that reproduce every table and figure.

Runtime is one to two minutes on a laptop. The notebook was executed end to end
before being committed (Python 3.10.11, numpy 2.2.6, pandas 2.3.3, matplotlib 3.10.9),
so the outputs stored in the file are real.

## Requirements

The install steps in the repository README, plus Jupyter:

```bash
pip install jupyterlab
jupyter lab
```

On a headless machine:

```bash
jupyter nbconvert --to notebook --execute tutorials/01_end_to_end_tutorial.ipynb
```

## What the tutorial is careful about

- Recovery is measured against the saved upstream assignments, so it is
  self-consistency, not prediction of an unseen section.
- Most of the recovery comes from the starting-state anchor; the pre-registered
  stress tests in `run_supplementary_experiments.py` isolate the neighbourhood term.
- A bias is a model parameter, not a drug dose.
- Each agent is a spatial ecological unit, not a single cell.
