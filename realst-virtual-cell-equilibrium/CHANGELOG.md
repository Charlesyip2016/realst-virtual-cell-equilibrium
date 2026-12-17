# Changelog

## 0.1.0

First public release of the spatial strategy-equilibrium analysis.

- Synchronous spatial-game equilibrium engine over k-nearest-neighbour graphs with
  a starting-state memory anchor (`src/equilibrium_engine.py`).
- Strategy-bias traversal, hysteresis, local stability and multi-basin analysis.
- Structural nulls: randomised neighbour edges at fixed out-degree, and permuted
  strategy labels. The no-interaction and mean-field arms are retained as a
  disclosed no-dynamics reference floor, not as independent confirmations.
- Planted synthetic benchmark with four layouts, three noise levels and five seeds.
- Derived inputs for the six spatial runs shipped in `data/derived_inputs/`, so the
  main results reproduce from a clone without installing Real-ST.
- Executable end-to-end tutorial (`tutorials/01_end_to_end_tutorial.ipynb`) with stored
  outputs, and a README tutorial section; the repo layout now separates the guided
  entry point from the full pipeline scripts.
