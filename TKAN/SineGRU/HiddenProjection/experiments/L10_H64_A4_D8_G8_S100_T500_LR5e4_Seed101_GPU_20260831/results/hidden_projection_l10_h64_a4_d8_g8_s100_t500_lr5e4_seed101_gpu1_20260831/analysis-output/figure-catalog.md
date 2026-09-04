# Figure catalog

## Figure 1: HiddenProjection energy versus training step

- Files: `figures/figure-01-hidden-projection-energy-vs-step.pdf`, `.svg`, `.png`.
- Purpose: record the full requested energy-per-site trajectory by step.
- Data: all 500 HiddenProjection rows; no filtering or downsampling.
- Caption requirements: energy is sampled before each update; 100 samples per
  step; the strong line is a trailing 10-step mean; the ribbon is within-step
  Monte Carlo SEM and not seed uncertainty.
- Observation: final E/N=-0.498090;
  last-10 mean E/N=-0.498351;
  the isolated low row at step 315 has
  within-step SD=0.883032/site.
- Interpretation: one-seed optimization behavior only.
- Implication: supplies the complete finite-budget trajectory for replication.

## Figure 2: HiddenProjection energy versus cumulative training time

- Files: `figures/figure-02-hidden-projection-energy-vs-time.pdf`, `.svg`, `.png`.
- Purpose: show how energy changed against actual recorded compute time.
- Data: all 500 HiddenProjection rows, including first-step tracing time.
- Caption requirements: cumulative time starts with the traced first update and
  excludes pre-training setup; the strong line is a trailing 10-step mean.
- Observation: recorded training time=180.015 s;
  first traced step=93.626 s.
- Interpretation: the initial time gap is compilation/tracing, not 93 seconds
  of steady-state optimization.
- Implication: separates time-to-first-update from recurring update cost.

## Figure 3: Parent versus HiddenProjection energy

- Files: `figures/figure-03-parent-vs-hidden-projection-energy.pdf`, `.svg`, `.png`.
- Purpose: compare the isolated hidden projection with its matched parent by
  both training step and cumulative time.
- Data: every training row from both seed-101 runs.
- Caption requirements: emphasize identical protocols, trailing 10-step means,
  different run dates, and the one-seed limitation.
- Observation: HiddenProjection minus parent last-10 E/N=+0.001371.
- Interpretation: descriptive ablation only; no inferential winner is supported.
- Implication: does not justify promotion without matched multi-seed evidence.

## Figure 4: Training-time comparison

- Files: `figures/figure-04-training-time-comparison.pdf`, `.svg`, `.png`.
- Purpose: record first-step tracing, recurring update time, and total training
  cost for the matched GPU runs.
- Data: synchronized per-step times from both complete runs.
- Caption requirements: identify the logarithmic step-time panel, total-time
  bars, RTX 4090 D GPU model, and runs performed on different dates.
- Observation: total-time ratio=1.140x; post-trace mean-step ratio=1.145x.
- Interpretation: implementation-cost evidence for this environment only.
- Implication: quantifies the compute budget for a multi-seed replication.
