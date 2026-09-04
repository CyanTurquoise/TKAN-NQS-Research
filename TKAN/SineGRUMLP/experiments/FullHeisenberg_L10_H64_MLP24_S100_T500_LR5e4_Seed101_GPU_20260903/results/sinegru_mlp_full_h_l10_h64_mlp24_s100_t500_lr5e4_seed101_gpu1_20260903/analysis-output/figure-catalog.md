# Figure catalog

## Figure 1: Full-Heisenberg training comparison

- Files: `figures/figure-01-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare the complete finite-budget energy trajectories.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: last-10 E/N is -0.499398 for SineKAN and -0.499282 for MLP.
- Interpretation: shows the branch-family trajectory change under matched surrounding workflow.
- Implication: identifies whether the MLP arm warrants multi-seed replication.

## Figure 2: MLP energy components

- Files: `figures/figure-02-mlp-energy-components.pdf`, `.svg`, `.png`.
- Purpose: separate diagonal and off-diagonal contributions during MLP training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: fresh MLP Ediag/N=-0.498260, Eoff/N=-0.000825.
- Interpretation: reveals whether a low total comes from the classical diagonal shortcut or connected quantum energy.
- Implication: blocks an energy-only architecture claim.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare total, diagonal, and off-diagonal checkpoint energies.
- Error bars: sample-level Monte Carlo SE for each fixed checkpoint/component.
- Observation: fresh total delta is +0.000114 E/N.
- Interpretation: distinguishes the physical source of any branch-family difference.
- Implication: determines whether the result changes the support-collapse hypothesis.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: compare Neel concentration, support, amplitude ratios, and phase alignment.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: exact-Neel delta=-0.0420; unique delta=+0.0005.
- Interpretation: tests whether MLP changes the collapse mechanism rather than only noisy energy rows.
- Implication: gates any claim that SineKAN is uniquely responsible.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probability during training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: this is a trajectory proxy, not exact Shannon entropy.
- Interpretation: shows how quickly each model concentrates its autoregressive distribution.
- Implication: helps distinguish delayed collapse from sustained support.
