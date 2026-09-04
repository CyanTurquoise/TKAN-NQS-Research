# Figure catalog

## Figure 1: Energy per training step
- Purpose: compare Adam, SR, and MinSR within each probability output.
- Data: every training row plus a ten-step moving mean; no filtering.
- Interpretation: use tail means rather than isolated minima.

## Figure 2: Step time
- Purpose: show tracing and recurring optimizer costs.
- Data: synchronized per-step wall times on RTX 4090 D GPUs.
- Caveat: the first step includes TensorFlow graph tracing.

## Figure 3: Total and steady-state time
- Purpose: quantify the compute cost of replacing Adam.
- Data: recorded 500-step sum and post-trace median.

## Figure 4: Checkpoint mechanisms
- Purpose: test whether endpoint differences correspond to connected amplitudes,
  phase relations, off-diagonal energy, or classical Néel concentration.
- Data: matched 100-sample seed-1901 checkpoint diagnostics.
