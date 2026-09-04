# Figure catalog

## figure-01-energy-vs-step

- Files: `figures/figure-01-energy-vs-step.pdf`, `.svg`, `.png`
- Purpose: paired softmax-versus-exact-MOD optimization dynamics.
- Data: six validated 500-row training CSVs.
- Display: faint raw rows plus a 10-step trailing arithmetic mean; no uncertainty
  ribbon because each curve is one seed.
- Caption requirements: state L=10, 100 samples/update, 500 Adam updates,
  seed 101, and that rows are training-batch estimates.
- Key observation: all MOD curves finish above their paired softmax parents.
- Caveat: trajectories are stochastic and autocorrelated.

## figure-02-training-time

- Files: `figures/figure-02-training-time.pdf`, `.svg`, `.png`
- Purpose: compare summed step time and post-trace median step time.
- Data: recorded `step_seconds` for all six complete runs.
- Display: paired colorblind-safe bars; no error bars because `n=1`.
- Caption requirements: identify the two TensorFlow environments and single-host
  measurement.
- Key observation: MOD runtime is close to its parent within each architecture.
- Caveat: cross-family time includes architecture and environment differences.
