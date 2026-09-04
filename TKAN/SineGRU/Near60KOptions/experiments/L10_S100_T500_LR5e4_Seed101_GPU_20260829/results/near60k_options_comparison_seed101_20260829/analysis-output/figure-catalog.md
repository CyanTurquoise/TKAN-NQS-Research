# Figure catalog

## Figures 1 and 2: Standalone option trajectories

- Files: `figure-01-branch-d12-energy-per-site-vs-step.*` and
  `figure-02-hidden-h66-energy-per-site-vs-step.*`.
- Purpose: record every requested energy-per-site training trajectory.
- Data: all 500 rows per option; no filtering or downsampling.
- Caption requirements: energy-before-update semantics, 100 samples/update,
  10-step moving mean, and within-step Monte Carlo SEM ribbon.
- Interpretation: one-seed optimization behavior only.

## Figure 3: Parent and near-60K options

- Files: `figure-03-parent-and-near60k-energy-comparison.*`.
- Purpose: compare full dynamics and the steps-350-to-500 tail.
- Data: all 500 rows from all three models.
- Observation: D12-parent delta=+0.000120;
  H66-parent delta=-0.000167 per site.
- Interpretation: descriptive matched-seed screening, not inferential evidence.
- Decision impact: determines which option, if any, merits seed replication.

## Figure 4: Training-time comparison

- Files: `figure-04-training-time-comparison.*`.
- Purpose: compare tracing, recurring update cost, and total recorded time.
- Data: synchronized per-step timing from all three GPU runs.
- Caption requirements: identify the logarithmic step-time panel and RTX 4090 D.
- Interpretation: implementation cost under the matched protocol.
