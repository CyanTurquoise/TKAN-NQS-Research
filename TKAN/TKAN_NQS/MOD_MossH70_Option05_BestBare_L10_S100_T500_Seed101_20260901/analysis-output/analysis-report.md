# Exact-MOD comparison analysis

## Analysis question

Under each model's frozen L=10, 100-sample, 500-step, seed-101 Adam protocol,
does replacing only the two-class softmax conditional with the exact square-
modulus rule improve energy per site or training time?

## Evidence boundary

The attached paper (DOI `10.1103/t2cg-kr7y`) establishes that MOD removes
softmax's exponential suppression in ensembles of randomly initialized
autoregressive states. Its VMC statement is preliminary, SR-based,
initialization-dependent, and explicitly model-dependent. These local tests use
2D complex NQS models, Glorot-derived initialization, and Adam, so they are
model-specific transfer tests rather than a paper reproduction.

## Validated design

- Each MOD arm changes only `softmax(r)` to `r^2 / sum_k r_k^2`.
- No denominator epsilon, floor, clamp, NaN repair, mixture, retry, or fallback.
- Each parent and MOD trajectory contains exactly 500 finite rows.
- Parent artifacts were SHA-256 verified before comparison.
- Primary metric: mean energy per site over rows 491-500; lower is better.
- Unit of analysis: independent seeded run; `n=1` per variant.
- Training rows are autocorrelated observations, not statistical replicates.

## Exact descriptive results

| Family | Softmax last-10 E/site | MOD last-10 E/site | MOD - Softmax | Softmax time | MOD time | Time ratio |
|---|---:|---:|---:|---:|---:|---:|
| Moss H70 | -0.653369 | -0.541702 | +0.111667 | 43.57 s | 43.88 s | 1.007x |
| Option 5 H128 | -0.574497 | -0.497934 | +0.076563 | 93.34 s | 94.19 s | 1.009x |
| Best bare H128 | -0.649488 | -0.637128 | +0.012361 | 145.41 s | 148.51 s | 1.021x |

Positive `MOD - Softmax` means MOD is worse. All three values are positive.
The degradation is largest for Moss H70 and base Option 5 and smaller, but still
material, for the best bare TKAN.

## Figure interpretation

### Figure 1: energy versus VMC step

- **Purpose:** determine whether MOD improves the optimization trajectory of
  each frozen parent.
- **Observation:** MOD finishes above its softmax parent in every panel. Base
  Option 5 repeatedly returns to the approximately `-0.5/site` region; Moss MOD
  remains far above Moss softmax; best-bare MOD descends further but does not
  recover its parent endpoint within 500 steps.
- **Interpretation:** under the unchanged Adam `5e-4` protocol, broader MOD
  support/scale invariance does not translate into lower finite-budget energy.
- **Implication:** do not promote exact MOD as a drop-in performance
  improvement for these models.

### Figure 2: measured training time

- **Purpose:** compare the requested compute cost within each parent/MOD pair.
- **Observation:** MOD changes runtime only modestly; the architecture and
  TensorFlow environment dominate the cross-family timing differences.
- **Interpretation:** the negative energy outcome is not explained by a
  substantial loss of step throughput.
- **Implication:** any next MOD study should target optimization geometry, not
  runtime engineering.

## Claim candidates

- Claim:
  - Source evidence: three paired one-seed 500-step trajectories.
  - Allowed wording: "Exact MOD did not improve the last-10 training energy for
    Moss H70, base Option 5, or the best bare TKAN under the frozen Adam
    protocol."
  - Forbidden stronger wording: "MOD is generally worse than softmax for NQS."
  - Uncertainty: one seed, training-batch metric, no independent final
    evaluation, and no SR or initialization-width sweep.
  - Next check: if MOD is retained, test probability-head gain, learning rate,
    regularized MinSR/SR, and sample count one factor at a time over multiple
    seeds.
  - Decision: keep as a bounded negative screening result.

- Claim:
  - Source evidence: summed per-step timing and post-trace median timing.
  - Allowed wording: "Exact MOD had similar order-of-magnitude training cost to
    softmax within each architecture."
  - Forbidden stronger wording: "MOD has no runtime overhead on all hardware."
  - Uncertainty: one host, one run, two TensorFlow environments.
  - Next check: repeat timing only if the numerical method advances.
  - Decision: keep as descriptive.
