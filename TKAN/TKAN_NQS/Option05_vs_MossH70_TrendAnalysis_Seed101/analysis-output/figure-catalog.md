# Figure catalog

## Figure 1: energy trajectory comparison

- Purpose: show where the two matched-budget trajectories differ in optimization timing.
- Data: both complete 200-row training CSVs.
- Lines: faint raw per-step estimates and opaque trailing-10 means.
- Observation: Option 05 descends earlier and plateaus around steps 110-180; Moss descends more gradually and continues improving later.
- Caveat: one seed; the curves are not independent statistical samples.

## Figure 2: concentration and variability diagnostics

- Purpose: test whether the different energy shapes coincide with probability concentration and local-energy variability.
- Top: trailing-10 mean of on-policy mean log P(s); less negative means a more concentrated sampled distribution.
- Bottom: trailing-10 mean of local-energy standard deviation per site.
- Observation: Option 05 concentrates much more and retains higher late local-energy variability.
- Caveat: these diagnostics support an optimization interpretation but do not identify a unique architectural cause.
