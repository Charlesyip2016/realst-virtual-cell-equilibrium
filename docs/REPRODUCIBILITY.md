# Reproducibility and numerical sensitivity

Measured on this project, not asserted.

## What is deterministic

Re-running the full workflow twice in the same environment gives **byte-identical**
results: `benchmark_equilibrium_recovery.csv` compared over all 186 rows × 14 columns,
0 differing cells. Seeds, tie-breaking and iteration order are fixed
(`config/datasets.json` plus deterministic tie handling in the engine), so the
analysis contains no run-to-run randomness.

## What moves between environments

Re-running the same code on the same inputs under a different numeric stack changed
**477 cells** of that file. The effect is small per value but not uniform:

| quantity | paper environment | this environment |
|---|---|---|
| mean `spatial_recovery` vs no-dynamics floor | 0.012230 | 0.012241 |
| paired Wilcoxon P for that comparison | 1.02e-5 | 4.71e-7 |
| synthetic 5% vs majority vote, mean difference | 0.013944 | 0.013815 |
| synthetic 10% vs majority vote, P | 0.301 | 0.211 |
| **synthetic 20% vs majority vote, mean difference / P** | **−0.0316 / 0.0310** | **−0.0286 / 0.0602** |
| synthetic 30% vs majority vote, mean difference / P | −0.0756 / 2.9e-6 | −0.0683 / 1.5e-4 |
| `rounds` to termination (mean over runs) | 4.02 | 3.69 |

Continuous metrics shift around 1e-4 to 3e-4, which is invisible at the three
decimals the manuscript prints. Counts are not: convergence round numbers and
`converged` flags do flip, and in the 20% synthetic row a two-sided P value moves
from below 0.05 to above it. **That one is conclusion-relevant, not cosmetic.**

## Likely mechanism, stated as a hypothesis

Two features combine. Interaction utilities are computed in `float32` via a matrix
product, and the update rule then adds a `1e-7` preference for an agent's current
strategy to make ties deterministic. A float32 reduction is only reproducible for a
fixed accumulation order, and BLAS chooses that order from its build and thread count.
Where two candidate strategies are within ~1e-7 of each other, the argmax flips, and
because the update is synchronous the difference propagates through the remaining
rounds. Consistent with this, the drift appears in near-tie situations and in the
round counts they change. This has not been isolated by ablation, so treat it as the
best explanation rather than a demonstrated cause.

## What to do if you are reproducing the reported numbers

1. Pin the numeric stack, including the BLAS and its thread count. Recording
   `numpy.__version__` alone is not enough.
2. Capture the environment alongside the results, for example:

   ```bash
   python -c "import sys,numpy,scipy;print(sys.version);print(numpy.__version__,scipy.__version__)"
   python -c "from threadpoolctl import threadpool_info;print(threadpool_info())"
   ```

3. If you need the exact printed values rather than the same qualitative result,
   re-run and compare against `outputs/tables/` before rewriting anything.

## What the manuscript is safe about

The direction and rough magnitude of every claim survive: spatial recovery exceeds
the no-dynamics floor modestly and the structural nulls by a large margin, basin
multiplicity persists, and the synthetic advantage-at-low-perturbation /
disadvantage-at-high-perturbation crossover persists. The specific 20% significance
call is the one place where the environment changes what a table says, and it should
be reported as a threshold-sensitive result rather than a stable one.
