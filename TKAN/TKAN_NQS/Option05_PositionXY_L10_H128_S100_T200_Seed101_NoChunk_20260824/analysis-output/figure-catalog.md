# Figure catalog

## Figure 1: Energy per site versus training step

- File stem: `figures/figure-01-energy-per-site-vs-step`.
- Purpose: determine whether position conditioning changes the optimization trajectory.
- Data: all 200 rows from each arm; thin raw estimates and thick trailing-10 means.
- Observation: compare the late-window level and the route taken to reach it.
- Interpretation boundary: no uncertainty band is shown because there is one seed.

## Figure 2: Training time

- File stem: `figures/figure-02-training-time`.
- Purpose: quantify runtime cost of the two additional deterministic input channels.
- Data: recorded total time and every per-update time from both runs.
- Observation: compare total time and post-trace step-time scale.
- Interpretation boundary: timing comes from separate executions and may reflect host load.
