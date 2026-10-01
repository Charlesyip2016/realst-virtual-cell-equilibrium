# Supplementary Algorithm Specification

## Purpose and scope

This appendix specifies the implemented spatial strategy-equilibrium engine. It is intended to make the computational procedure auditable and reproducible. The method is an equilibrium-analysis layer for spatial ecological observation units. It is not a molecular whole-cell simulator, a single-cell classifier, a causal ligand-receptor model or a clinical response predictor.

## 1. Input contract

For each run, the engine receives:

- a coordinate matrix $X=(x_i,y_i)$, one row per spatial observation;
- a stable observation identifier for each row;
- an initial strategy label and a saved terminal Real-ST strategy label;
- an ordered set of canonical strategies, of cardinality $K$;
- run metadata including source group and replication category.

An agent is one spatial observation unit. It may be a multicellular Visium spot, a coarse annotated observation or an aggregated Visium HD pseudo-spot. It is not assumed to be a literal single cell.

The current real-data workflow uses the saved terminal labels as the reference state for the equilibrium experiments. In `run_experiments.py`, the reference labels are copied into `initial_labels` before the model is built. Thus, the recovery target and the labels used to estimate the empirical interaction matrix arise from the same reference input. This is deliberate and must be interpreted as a self-consistency and perturbation-robustness analysis, not as independent prediction of an unseen biological equilibrium.

The label source is named once. "Real-ST" denotes the upstream real-data workflow that produced these inputs: each public h5ad file was reduced to a 44-marker expression matrix with a per-spot cell-type annotation, and an earlier spatial-game run over those inputs recorded its assignments round by round, the final round supplying the reference labels shipped here. That workflow is outside this release; its marker selection, its cell-type annotation and its derivation of strategy labels from them are not re-derived, reproduced or independently audited by any analysis in this paper.

## 2. Spatial graph

For $n$ observations, a $k$-nearest-neighbour graph is constructed from the observed coordinates. The default is $k=6$. A KD-tree returns the nearest $k$ neighbours after excluding the observation itself:

$$
N_i=\operatorname{kNN}(x_i,k).
$$

The graph is stored as an integer array of shape $n\times k$. Neighbour edges are directed in this representation because each observation carries its own neighbour list; the graph is not symmetrised, so the out-degree is $k$ for every observation while the in-degree is free to vary.

## 3. Empirical interaction matrix

Let $z_i\in\{1,\ldots,K\}$ be the reference strategy of observation $i$. For source strategy $a$ and neighbour strategy $b$, the smoothed count is

$$
C_{ab}=\lambda+\sum_{<local-checkout>,z_i=a}\ \sum_{j\in N_i}\mathbb{I}(z_j=b),
$$

where $\lambda=0.5$ is the Laplace smoothing constant. The conditional neighbour frequency is

$$
P(b\mid a)=\frac{C_{ab}}{\sum_{b'}C_{ab'}}.
$$

The global reference frequency is $q_b$. The raw enrichment is

$$
R_{ab}=\log\!\left(\frac{P(b\mid a)+10^{-8}}{\max(q_b,\,10^{-8})}\right).
$$

Each row is centred by subtracting its row mean, then clipped to $[-2.5,\,2.5]$:

$$
W_{ab}=\operatorname{clip}\!\left(R_{ab}-\frac{1}{K}\sum_{b'}R_{ab'},\ -2.5,\ 2.5\right).
$$

The resulting $W$ is stored as a float32 matrix. It is an empirical association matrix estimated from the reference labels; its entries are not causal interaction coefficients.

## 4. Synchronous update rule

At round $t$, each observation carries a current strategy $z_i^{(t)}$. Its neighbourhood composition is

$$
f_{ib}^{(t)}=\frac{1}{k}\sum_{j\in N_i}\mathbb{I}\!\left(z_j^{(t)}=b\right).
$$

The starting-state memory utility is

$$
M_{ia}=m\,\mathbb{I}\!\left(a=z_i^{(0)}\right),
$$

where $m=0.6$. The interaction utility for candidate strategy $a$ is

$$
U_{ia}^{(t)}=M_{ia}+\alpha\sum_b f_{ib}^{(t)}W_{ab}+\beta_a,
$$

where $\alpha=0.5$ and $\beta_a$ is the explicitly supplied strategy bias. All observations are updated synchronously:

$$
z_i^{(t+1)}=\arg\max_a U_{ia}^{(t)}.
$$

The strategy an observation currently holds receives an additive tie preference of $10^{-7}$, which breaks exact utility ties in favour of no change. No stochastic update is used in the spatial model. The simulation stops at an exact fixed point, at a detected repeated state, or after 40 rounds. Algorithm 1 states the procedure in full.

**Algorithm 1.** Synchronous spatial best-response equilibrium update.

```text
Input   x[1..n]           observed coordinates
        z_ref[1..n]       reference strategy labels, z_ref in {1..K}
        k                 neighbour count per observation   (default 6)
        m, alpha          memory and interaction weights    (0.6, 0.5)
        beta[1..K]        strategy bias vector              (all 0 unless dosed)
        T                 maximum rounds                    (40)
        eps               tie preference                    (1e-7)
        mode              spatial | no_spatial | no_interaction
                          | static | random_edges
Output  z[1..n]           terminal labels
        p[1..K]           terminal strategy fractions
        (rounds, converged, cycle_length, trajectory)

 1  N      <- kNN(x, k)                                  # section 2
 2  W      <- InteractionMatrix(z_ref, N, K, lambda=0.5,  # section 3
             centre_rows, clip=[-2.5, 2.5])
 3  z      <- starting labels supplied by the experiment
 4  if mode = static then return z, fractions(z), converged=true, rounds=0
 5  A[i,a] <- m for a = z[i], else 0        # memory anchor, built ONCE from
 6                                            the STARTING labels and never
                                            re-anchored inside the loop
 7  if mode = random_edges then
 8      N  <- seeded uniform draws in {1..n}, shape n x k
 9                                            # out-degree k preserved exactly;
10                                            # in-degree is NOT preserved
11  seen   <- { serialise(z) : 0 }
12  for t <- 1 to T do
13      if   mode = no_interaction then  F <- 0 matrix n x K
14      elif mode = no_spatial     then  F[i,:] <- fractions(z) for every i
15      else                                  # observed or randomised topology
16          F[i,b] <- (1/k) * |{ j in N_i : z[j] = b }|
17      U <- A + alpha * (F . W_transpose) + beta          # n x K, vectorised
18      U[i, z[i]] <- U[i, z[i]] + eps     for every i     # tie preference
19      z_new[i]   <- argmax_a U[i,a]      for every i     # synchronous
20      change     <- |{ i : z_new[i] != z[i] }| / n
21      z <- z_new ;  append fractions(z) to trajectory
22      if change = 0 then return z, fractions(z), converged=true, t, 0
23      if serialise(z) in seen then
24          return z, fractions(z), converged=false, t, cycle_length
25                                      = t - seen[serialise(z)]
26      seen[serialise(z)] <- t
27  return z, fractions(z), converged=false, T, 0     # round limit reached
```

Lines 5 and 22 are the reason the no-dynamics controls behave as they do: because the anchor is constructed from the starting labels and, once the neighbour term is removed or made spatially uniform, nothing else in $U_{ia}$ varies between agents, line 19 returns each agent's own starting label and the update is the identity map.

## 5. Analysis modes and controls

The implemented modes are:

| Mode | Definition | Interpretation |
| --- | --- | --- |
| `spatial` | Observed $k$NN composition multiplied by $W$ | Full empirical spatial update |
| `no_spatial` | Global current composition repeated for every observation | Mean-field spatial ablation |
| `no_interaction` | Interaction utility removed | Memory plus bias only |
| `static` | Input labels returned without updating | Endpoint/static control |
| `random_edges` | Neighbour array replaced by seeded uniform draws of the same $n\times k$ shape | Topology null: fixed out-degree, randomised in-degree |
| permuted-label null | Reference labels permuted before model construction | Strategy-identity null |

The `random_edges` null preserves the number of neighbours per observation but not the in-degree distribution of the observed $k$NN graph, which is skewed because hub observations appear in many neighbour lists. It therefore isolates the identity of who is adjacent to whom under a fixed neighbourhood size, and it is described that way in the main text.

The permuted-label null retains the original reference labels as the comparison target but estimates the interaction matrix from permuted labels. Results from these controls are computational benchmark results, not biological significance tests.

## 6. Strategy-bias traversal

One strategy is assigned a bias value while all other strategy biases remain zero. The grid is

$$
\{-0.60,\ -0.45,\ -0.30,\ -0.15,\ 0,\ 0.15,\ 0.30,\ 0.45,\ 0.60\}.
$$

These values are dimensionless model parameters. They are not drug doses, calibrated concentrations or treatment effect sizes. For each strategy and bias, the model starts from the reference labels in the independent scan. The target-strategy fraction, centre/periphery fractions, entropy, convergence, cycle status and composition distances are recorded.

For path dependence, the previous terminal labels are carried forward while traversing the bias grid from low to high and from high to low. The hysteresis gap at a shared bias is the absolute difference between the target-strategy fractions reached by the two paths.

## 7. Stability and basin analysis

### Local stability

Five seeded perturbations change 5% of reference labels. Each selected label is changed to a different canonical strategy. The outputs measure exact label recovery relative to the unperturbed control and the JSD between terminal and control compositions.

### Basin starts

Initial perturbation fractions are 0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30 and 0.40. The zero fraction uses one deterministic start; nonzero fractions use five seeds. Terminal composition vectors are processed in input order by a greedy representative algorithm. A terminal composition joins the first existing basin whose JSD to its current representative is at most 0.08; otherwise a new basin is opened. Basin IDs are therefore computational clustering labels and are order dependent. They are not experimentally demonstrated attractors.

## 8. Metrics

Strategy fractions are normalised counts,

$$
p_a=\frac{1}{n}\sum_i \mathbb{I}(z_i=a).
$$

The JSD used throughout is the square root of the average KL divergence to the midpoint distribution, with base-2 logarithms. The L1 composition shift is

$$
\lVert p-p_{\mathrm{ref}}\rVert_1=\sum_a\lvert p_a-p_{\mathrm{ref},a}\rvert.
$$

Exact recovery is the fraction of observations whose terminal label equals the designated reference or planted label. Normalised entropy is Shannon entropy divided by $\log K$, computed over strictly positive strategy fractions.

## 9. Synthetic benchmark

The planted benchmark uses four layouts: core-periphery, stripes, patches and mixed ecology. Each layout is evaluated at three equilibrium-noise levels, four initial perturbation fractions and five seeds. Methods are spatial game, no-spatial, static, random edges and majority vote. Recovery is measured against the known planted reference state. This benchmark evaluates software behaviour and controlled recovery boundaries; it is not biological validation.

## 10. Biological and external-method analyses

Strategy-module scores are mean log1p expression over available genes. One-versus-rest AUC measures consistency between expression-informed modules and saved strategy labels. Because both the labels and the modules are derived from expression-informed inputs, AUC is reported as construct consistency. A non-overlap or leave-one-module-out analysis is required before interpreting it as independent classification accuracy.

Squidpy is used for six-neighbour label neighbourhood enrichment with 200 permutations. STAGATE is used for descriptive representation concordance on full breast matrices. LIANA uses its official consensus resource with measured-gene filtering. CellChat and COMMOT are evaluated only on pre-locked strategy/pathway axes. These are task-matched checks and not a common performance benchmark.

## 11. Complexity and memory

KD-tree graph construction is approximately $O(n\log n)$ for two-dimensional coordinates, subject to implementation details. Each update computes neighbourhood fractions in approximately $O(nk)$ operations and the utility product in approximately $O(nK^2)$ in the dense formulation. Memory is dominated by the coordinate array, the neighbour array $O(nk)$, the current labels $O(n)$ and the interaction matrix $O(K^2)$. With $K=8$ and $k=6$ the interaction matrix is negligible relative to the spatial arrays.

## 12. Reproducibility interface

The main workflow is controlled by `config/datasets.json`, which records datasets, bias values, neighbour sizes, memory and interaction weights, maximum rounds, perturbation fractions and seeds. The primary command is:

```text
python run_experiments.py --project-root <project-root> --config config/datasets.json --output-dir outputs
```

The synthetic benchmark is:

```text
python run_synthetic_benchmark.py --output-dir outputs/synthetic_benchmark
```

The submission package contains processed CSV source data, saved histories, configuration, code and file manifests. External Python and R installations are referenced in the runtime manifest rather than copied into the manuscript package.

## 13. Interpretation boundary

The strongest defensible claim is that the implementation provides an auditable way to examine how reference-state strategy identity, spatial topology, strategy bias and starting state jointly shape computational equilibria under a specified empirical update rule. The data do not establish molecular causality, independently observed biological attractors, calibrated treatment responses or patient-level clinical prediction.
