# Figure catalog

## Figure 1: Full-Heisenberg training comparison

- Files: `figures/figure-01-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare complete native-KAN and matched-MLP trajectories.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: last-10 E/N is -0.544820 for KAN and -0.118301 for MLP.
- Interpretation: shows the finite-budget effect of the branch family.
- Implication: determines whether either result warrants seed replication.

## Figure 2: Component trajectories

- Files: `figures/figure-02-component-trajectories.pdf`, `.svg`, `.png`.
- Purpose: separate diagonal and off-diagonal learning in each arm.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: fresh KAN/MLP off-diagonal E/N values are -0.154936/-0.050788.
- Interpretation: distinguishes classical diagonal descent from connected physics.
- Implication: blocks total-energy-only conclusions.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare independently sampled total, diagonal, and off-diagonal energy.
- Error bars: fixed-checkpoint sample-level Monte Carlo SE.
- Observation: total MLP-minus-KAN delta=+0.429834 E/N.
- Interpretation: identifies the component responsible for the difference.
- Implication: changes belief about the branch substitution mechanism.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: compare Neel concentration, support, connected ratios, and phase.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: exact-Neel delta=-0.0170; unique delta=+0.0375.
- Interpretation: distinguishes quantum support from a classical low-energy mode.
- Implication: gates claims about branch-family escape.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probabilities during training.
- Data: all 500 rows; 10-step arithmetic moving means.
- Observation: plotted values are support proxies rather than exact entropy.
- Interpretation: shows when each autoregressive distribution concentrates.
- Implication: separates delayed collapse from sustained support.
