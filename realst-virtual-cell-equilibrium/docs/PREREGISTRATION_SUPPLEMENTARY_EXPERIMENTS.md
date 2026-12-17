# Pre-registration: three supplementary experiments

Locked **before** any of the numbers below were computed. If a result contradicts a
prediction, the result stands and the claim changes; the decision rules below are not
negotiable after the fact. Companion script: `run_supplementary_experiments.py`.

## 0. Units, pseudoreplication and what is fixed

- **Independent unit** = one dataset-run (the six executable spatial runs), or one
  ordered dataset *pair* for transfer experiments. **A spot is not a unit.** Any
  statement of the form "over n = 2246 spots, p …" is invalid here and will not be
  produced.
- All comparisons are **paired within unit** (same input, same seed, same graph, same
  numeric process), so the unit-level baseline differences cancel. This is a
  randomized complete block design with `unit` as block and `method`/`arm` as
  treatment; the block term enters through pairing, not as a fixed effect.
- Fixed and logged for every arm: `k = 6`, `interaction_weight = 0.5`,
  `laplace = 0.5`, `max_rounds = 40`, perturbation fraction 0.05, seed 0, and the
  numeric stack (`numpy`/`scipy` version and BLAS thread count).
- **Numeric-environment control.** Cross-environment drift of 1e-4 to 3e-4 was already
  measured on this project, and one synthetic P value crossed 0.05 because of it. Every
  comparison here is therefore run twice in two separate processes and must agree to
  1e-12 on the *sign* of every paired difference; any arm that disagrees is reported as
  threshold-sensitive rather than as a result.

## 1. Power reality, stated up front

With 6 paired units the two-sided Wilcoxon signed-rank test has a **minimum attainable
p of 0.03125**, reached only when all six differences share one sign. Therefore:

- p-values are reported but are **not** the primary criterion.
- Primary criterion is **sign consistency across all six units + effect size with a
  bootstrap CI that excludes the smallest value the design could plausibly confuse with
  zero**.
- Any claim needing finer resolution than "all six agree" is labelled underpowered, not
  non-significant. The 12-scenario synthetic set is used to add strata, not to fake n.

## 2. Experiment A — anchor-free 2×2 factorial (decisive for "does the dynamics matter")

The present design cannot separate mean-field from neighbourhood-mediated coupling
because the memory anchor makes the update the identity map in the ablated arms. Removing
the anchor removes that collapse.

| factor | level 0 | level 1 |
|---|---|---|
| anchor (memory weight) | 0.0 | 0.6 |
| coupling | mean field (global current composition) | neighbourhood (observed kNN composition) |

Four cells, same estimator, same reference state, same seeds.

- **Primary contrast:** neighbourhood − mean-field recovery **at anchor = 0**.
  This is the interaction term of the 2×2, and it is the quantity the current manuscript
  concedes it cannot measure.
- **Secondary:** anchor effect within each coupling level (does starting-state memory
  dominate spatial information?).

**Pre-registered predictions.** If spatial coupling carries information beyond a global
composition term, neighbourhood > mean field at anchor = 0 in all six runs. If the two
are indistinguishable, **the paper's "spatial" framing does not survive this experiment
and must be narrowed** to "an auditable counterfactual equilibrium layer", with the
mechanistic reading removed. That outcome is a legitimate result and will be reported as
such, not rescued by re-tuning weights. One exploratory weight grid is permitted and must
be labelled post hoc.

## 3. Experiment B — out-of-sample interaction matrix (turns 0.962 into a prediction)

Currently the reference labels generate the interaction matrix *and* are the recovery
target. Break the loop two ways:

1. **Cross-section transfer.** Estimate W from section X, freeze it, run the game on
   section Y with Y's own coordinates and its own starting labels, then score the
   terminal state against Y's reference labels. Both directions for each pair.
2. **Leave-one-module-out.** Re-estimate W with one strategy's rows removed from the
   count table, then ask whether the model still recovers that strategy's spots.

- **Primary metric:** exact-label recovery under transferred W, versus two anchors that
  bound any interpretation: the unperturbed floor `1 − round(0.05n)/n` and the global
  marginal argmax.
- **Secondary:** composition JSD to the target reference.

**Pre-registered prediction and the honest failure mode.** If transfer recovery sits at
or near the floor, then the current 0.962 is essentially a self-consistency statistic and
the abstract's robustness language must be rewritten as such. Expect partial transfer at
best: interaction structure is estimated on one section's label marginal, so a section
with different strategy prevalence cannot be reproduced exactly. A *negative* transfer
result is the single most likely outcome of the three experiments and is still informative.

## 4. Experiment C — same-task competitor baselines (replaces triangulation)

Task: **predict the reference strategy label of each observation from its spatial
neighbourhood**, scored by exact-label recovery on the same six runs.

Baselines, all reimplemented from standard definitions in numpy, all given the same
inputs the game gets:

| id | method |
|---|---|
| `majority_knn` | unweighted majority vote over the k = 6 nearest neighbours |
| `weighted_knn` | inverse-distance weighted neighbour vote |
| `mean_field` | argmax of the global reference marginal (no spatial term) |
| `label_prop` | clamped label propagation on the kNN graph |
| `mrf_icm` | multinomial MRF, iterated conditional modes, same interaction matrix as the game |

The game itself, with its own interaction matrix, is one arm in the same table.

**Honest labelling constraint.** These are faithful reimplementations of standard
approaches, **not** published tools run at their own defaults. `SPARK`, `GraphSpaRC`,
`HiSOF` and `BayesSpace` are the comparisons a reviewer will actually want; they are not
installed on this machine and will not be simulated or quoted from memory. Experiment C is
therefore explicitly titled "same-task baselines" and the manuscript must not call it a
state-of-the-art comparison. Adding a named tool is a separate install-and-run step.

**Pre-registered criterion:** the game must beat *all* baselines, not a subset, and the
margin must be reported. If `mrf_icm` matches the game — plausible, since it shares the
interaction matrix — then what the game adds is the **synchronous counterfactual update
and the dose/path apparatus**, not predictive accuracy, and the Contribution paragraph
gets rewritten to say that.

## 5. Multiplicity and reporting

- One primary metric per experiment, declared above: A = paired recovery difference at
  anchor 0; B = transfer recovery minus floor; C = game minus best baseline.
- Holm correction across the three families' secondary metrics only; primaries need no
  correction because each family has exactly one.
- Every arm ships as a row in `outputs/tables/supplementary_experiments.csv` with its
  unit, seed, parameter values and numeric-environment stamp, so a reader can re-run any
  single cell.
- Negative and null outcomes are written into the manuscript, not into a supplement.

## 6. Cost

Engine runs are milliseconds per simulation and the full six-run experiment is about 10 s
per dataset. A: 4 cells × 6 runs. B: 15 ordered pairs + 8 leave-one-module settings.
C: 5 baselines × 6 runs. All fit comfortably in one session; no new data download, no
GPU, no change to any existing reported number.
