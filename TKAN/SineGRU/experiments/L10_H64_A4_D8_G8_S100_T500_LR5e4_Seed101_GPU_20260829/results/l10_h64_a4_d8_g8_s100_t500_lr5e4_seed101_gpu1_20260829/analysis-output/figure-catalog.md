# Figure catalog

## Figure 1: Energy per site versus training step

- Files: `figures/figure-01-energy-per-site-vs-training-step.pdf`, `.svg`, `.png`.
- Purpose: show whether the one-seed VMC trajectory lowers and stabilizes its
  sampled energy during the 500-update budget.
- Data: every row of `training.csv`; no filtering or downsampling.
- Caption requirements: state L=10, 100 samples/update, seed 101, energy-before-
  update semantics, 10-step moving mean, and that the ribbon is within-step SEM.
- Observation: first E/N=0.015781, final
  E/N=-0.500018, last-10 mean
  E/N=-0.499722.
- Interpretation: descriptive optimization behavior for one seed only.
- Decision impact: determines whether matched multi-seed evaluation is worth
  running; it cannot establish an architecture comparison.

## Figure 2: Step time versus training step

- Files: `figures/figure-02-step-time-vs-training-step.pdf`, `.svg`, `.png`.
- Purpose: separate first-step tracing cost from steady-state GPU update time.
- Data: synchronized wall time for every optimizer step in `training.csv`.
- Caption requirements: identify the logarithmic y-axis and RTX 4090 D GPU.
- Observation: first step=82.504 s; median later
  step=0.151 s.
- Interpretation: the first step includes TensorFlow graph tracing; later values
  represent the recurring full-batch update cost.
- Decision impact: estimates the compute budget for seed replication.
