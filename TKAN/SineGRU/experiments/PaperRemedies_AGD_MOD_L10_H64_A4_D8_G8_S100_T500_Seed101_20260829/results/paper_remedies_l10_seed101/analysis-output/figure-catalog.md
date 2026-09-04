# Figure catalog

## Figure 1: Energy per site comparison
- Purpose: test whether either paper remedy sustainably lowers ordinary sampled
  energy versus the matched baseline.
- Data: all 500 rows per arm; raw curves plus 10-step moving means.
- Interpretation rule: use tail means, not isolated minima.

## Figure 2: Entropy proxy comparison
- Purpose: test whether the remedies delay or prevent probability-support
  collapse.
- Data: negative mean log probability for each sampled training batch.
- Caveat: this is a self-sampled entropy proxy, not exact wavefunction entropy.

## Figure 3: Training-time comparison
- Purpose: quantify total and steady-state compute costs.
- Data: synchronized step timings; first step includes TensorFlow tracing.

## Figure 4: Checkpoint mechanism comparison
- Purpose: distinguish energy changes caused by connected amplitudes from a
  classical Néel diagonal endpoint.
- Data: matched 100-sample, seed-1901 post-checkpoint diagnostics.
- Caveat: one diagnostic batch per one-seed checkpoint.
