# Software Reuse Guide

## Input Contract

Each dataset requires:

1. A coordinate CSV indexed by spatial observation ID with `x` and `y` columns.
2. A Real-ST iteration-history JSON containing round-level `assignments` maps.
3. Dataset metadata defining biological source group and replication type.

The public API treats observations as virtual ecological agents. A Visium spot is therefore a multicellular virtual agent, and an aggregated Visium HD pseudo-spot is a virtual spatial ecological unit rather than a literal single cell.

## Command-Line Interface

```powershell
pip install -e virtual_cell_equilibrium_upgrade
realst-equilibrium --project-root <local-checkout>空间博弈
realst-equilibrium-synthetic
```

Every analysis setting is recorded in `config/datasets.json`. Output tables are tidy CSV files with one row per dataset, strategy, dose, path direction, seed, or benchmark condition.

## Python API

```python
from virtual_cell_equilibrium import EmpiricalSpatialEquilibriumModel

model = EmpiricalSpatialEquilibriumModel(dataset_state, k=6)
control = model.simulate()
counterfactual = model.simulate(strategy_bias={"support": 0.3})
```

## Extending To New Datasets

Add a dataset record to `config/datasets.json`; do not modify the engine. Technical reruns of the same assignments should use `replication_type: technical_reproduction`. Biological replication summaries automatically exclude technical duplicates and exact duplicate assignment hashes.

## Reproducibility Guarantees

- Deterministic synchronous updates.
- Explicit random seeds for graph, label, and initial-state perturbations.
- Fixed canonical strategy order.
- Machine-readable dataset hashes and replication labels.
- Unit tests for graph construction, deterministic simulation, dose direction, basin clustering, planted layouts, and majority-vote baseline behavior.

## Interpretation Boundary

This software analyzes local equilibrium sensitivity around Real-ST terminal states. It is not a whole-cell molecular simulator, a patient digital twin, or a clinical treatment recommendation system.

