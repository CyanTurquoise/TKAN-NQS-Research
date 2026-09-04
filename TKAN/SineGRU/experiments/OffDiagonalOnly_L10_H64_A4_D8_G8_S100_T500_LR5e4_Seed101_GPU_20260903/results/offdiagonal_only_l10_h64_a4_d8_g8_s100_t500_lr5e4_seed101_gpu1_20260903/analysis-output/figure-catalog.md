# Figure catalog

## Figure 1: Full-energy training comparison

- Files: `figures/figure-01-full-energy-training-comparison.pdf`, `.svg`, `.png`.
- Purpose: compare the physical full-Heisenberg trajectory even though only one arm optimizes it.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: final fresh full E/N is -0.499199 for the control and -0.125009 for off-diagonal-only training.
- Interpretation: shows the physical cost or benefit of removing the diagonal term.
- Implication: off-diagonal improvement must not be mistaken for full-Hamiltonian improvement.

## Figure 2: Off-diagonal-arm component dynamics

- Files: `figures/figure-02-offdiagonal-training-components.pdf`, `.svg`, `.png`.
- Purpose: show the optimized off-diagonal term and the unoptimized diagonal response on the same samples.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: the final checkpoint has fresh Eoff/N=-0.024419 and Ediag/N=-0.100590.
- Interpretation: separates direct objective learning from collateral diagonal changes.
- Implication: determines whether a later continuation back to the full Hamiltonian is mechanistically motivated.

## Figure 3: Fresh energy decomposition

- Files: `figures/figure-03-fresh-energy-components.pdf`, `.svg`, `.png`.
- Purpose: compare total, diagonal, and off-diagonal energies using independent fixed-checkpoint samples.
- Error bars: sample-level Monte Carlo SE for each fixed checkpoint and component.
- Observation: off-diagonal delta is -0.024375 E/N.
- Interpretation: directly tests whether removing the diagonal reward exposes learnable exchange energy.
- Implication: changes belief about representation/optimization versus diagonal-shortcut competition.

## Figure 4: Support and connected physics

- Files: `figures/figure-04-support-and-connected-physics.pdf`, `.svg`, `.png`.
- Purpose: require amplitude support and phase alignment alongside energy.
- Data: 2,000 fresh samples per fixed checkpoint.
- Observation: connected-ratio factor=1107.203x; exact-Neel delta=-0.9585.
- Interpretation: distinguishes genuine connected-wavefunction learning from another concentrated classical mode.
- Implication: gates any claim that SineGRU detected the off-diagonal term.

## Figure 5: Support-concentration proxy

- Files: `figures/figure-05-support-concentration-proxy.pdf`, `.svg`, `.png`.
- Purpose: compare sampled whole-configuration log probability during training.
- Data: all 500 pre-update rows; 10-step arithmetic moving means.
- Observation: trajectories are descriptive support proxies, not exact entropies.
- Interpretation: shows whether either objective drives rapid autoregressive concentration.
- Implication: helps localize a failure to support collapse rather than phase capacity alone.
