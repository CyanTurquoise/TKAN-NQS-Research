# Figure catalog

## Figure 1: ResidualAdded energy per site versus training step

- Files: `figures/figure-01-residual-added-energy-per-site-vs-step.pdf`, `.svg`, `.png`.
- Purpose: record the complete requested ResidualAdded training trajectory.
- Data: all 500 ResidualAdded rows; no filtering or downsampling.
- Caption requirements: state energy-before-update semantics, 100 samples/update,
  the 10-step moving mean, and that the ribbon is within-step Monte Carlo SEM.
- Observation: final E/N=-0.499601;
  last-10 mean E/N=-0.499571.
- Interpretation: one-seed optimization behavior only.
- Decision impact: establishes whether the residual route merits replication.

## Figure 2: Parent versus ResidualAdded energy

- Files: `figures/figure-02-parent-vs-residual-added-energy.pdf`, `.svg`, `.png`.
- Purpose: compare the isolated residual addition with its matched parent.
- Data: every training row from both seed-101 runs.
- Caption requirements: emphasize identical protocols and one-seed limitation.
- Observation: ResidualAdded minus parent last-10 E/N=+0.000151.
- Interpretation: descriptive ablation, not inferential evidence.
- Decision impact: lower values favor retaining the route for multi-seed testing.

## Figure 3: Training-time comparison

- Files: `figures/figure-03-training-time-comparison.pdf`, `.svg`, `.png`.
- Purpose: separate first-step tracing and recurring update cost, then compare totals.
- Data: synchronized per-step times from both runs.
- Caption requirements: identify the logarithmic step-time panel and RTX 4090 D.
- Observation: total-time ratio=1.049x.
- Interpretation: records implementation cost under the matched GPU protocol.
- Decision impact: quantifies replication budget.
