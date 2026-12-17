# Methods And Benchmark Protocol

## Spatially Grounded Virtual Agents

Each spatial observation was represented as a virtual ecological agent carrying an observed coordinate and a terminal Real-ST strategy label. Depending on platform resolution, an agent represents a Visium multicellular spot, a coarse annotated spatial observation, or an aggregated Visium HD ecological unit. The saved Real-ST terminal state was treated as the baseline game equilibrium.

## Empirical Interaction Estimation

For each dataset, a six-nearest-neighbor graph was constructed from observed coordinates. Strategy-by-strategy interaction weights were estimated as log enrichment of directed neighbor strategy frequencies relative to global equilibrium frequencies, with Laplace smoothing, row centering, and clipping to prevent rare-state divergence. No drug label, clinical outcome, or future dose-response result entered this estimation.

## Counterfactual Equilibrium Update

At every synchronous round, each agent selected the strategy maximizing the sum of starting-state memory, empirical neighborhood interaction utility, and an explicit strategy bias. Memory was anchored to each experiment's starting state, not to the unperturbed terminal label. Consequently, perturbed labels were not automatically restored by no-interaction controls. Updates stopped at an exact fixed point, a detected cycle, or 40 rounds.

## Systematic Strategy-Dose Experiments

Each of eight strategies was perturbed independently at nine bias levels from -0.60 to +0.60. Primary outputs were terminal target-strategy fraction, center and periphery fractions, equilibrium-composition distance from control, convergence, cycle detection, and ecological diversity. Macro-ecological endpoints were malignant expansion (`proliferate + invade`), immune pressure (`attack`), stromal barrier (`support + suppress + resist`), dormancy, and normalized strategy diversity.

## Stability And Equilibrium Basins

Local stability was evaluated by changing 5% of equilibrium labels under five seeds and measuring exact return to the unperturbed control and composition Jensen-Shannon distance. Basin structure was evaluated across 36 initial conditions spanning 0% to 40% label perturbation. Terminal compositions were assigned to the same basin when their Jensen-Shannon distance was at most 0.08. Basin count, dominant-basin fraction, normalized basin entropy, and maximum displacement from control were reported.

## Path Dependence And Hysteresis

For every strategy, dose was traversed from negative to positive and from positive to negative while carrying the previous terminal state into the next dose. The absolute difference between ascending and descending target-strategy fractions at the same dose defined the hysteresis gap.

## Strict Baselines And Nulls

The 5% perturbation-recovery benchmark compared the full spatial model with no-spatial mean-field updates, no-interaction updates, endpoint-static controls, randomized neighbor graphs, and permuted strategy-label controls. Neighborhood sensitivity was tested at k = 4, 6, 8, and 12. A separate planted benchmark compared the spatial game with majority-vote smoothing, no-spatial, static, and randomized-edge baselines across 12 synthetic spatial ecologies, four perturbation levels, and five seeds.

## Cross-Cohort Reproduction

Biological reproduction used independent breast A1/A2 sections and two distinct colorectal or colon HD inputs. A colorectal technical rerun with an exact matching assignment hash was retained for procedural audit but excluded from biological concordance. For each ecological endpoint, strategy sensitivity rankings were compared between independent cohorts using Spearman correlation. Top-strategy agreement and dose-response direction concordance were also reported.

## Statistical Boundary

Dataset and section, not spot, were treated as the independent biological replication unit. Spot-level recovery metrics characterize computational stability and must not be interpreted as patient-level inferential sample sizes.

