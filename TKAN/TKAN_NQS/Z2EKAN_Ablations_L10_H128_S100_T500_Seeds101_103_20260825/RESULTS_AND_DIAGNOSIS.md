# Z2-EKAN-TKAN 500-step ablation results and diagnosis

## Status and evidence boundary

All 21 planned GPU training attempts were executed under the frozen protocol in
`EXPERIMENT_CONTRACT.md`. Every attempt contains 500 ordered training rows, a
start event, a completion event, result metadata, and a checkpoint. Twenty runs
are finite. `z2_1branch_dropin/seed_102` first becomes nonfinite at step 201;
therefore that arm and all three contrasts involving it have no valid
three-seed endpoint. The run was not retried, repaired, imputed, truncated, or
replaced.

The primary endpoint is the mean sampled energy per site over updates 491-500.
Values below are mean +/- sample standard deviation over the three paired seeds
for arms with three finite runs.

| Arm | Trailing-10 energy/site | Result relative to five-branch full Z2 |
|---|---:|---|
| Original B-spline 1-branch | -0.452208 +/- 0.147831 | Highly seed-dependent |
| Z2 1-branch drop-in | Not evaluable | One of three runs became nonfinite |
| Z2 1-branch full | -0.509143 +/- 0.001300 | +0.009336/site improvement; unsupported as the main remedy |
| Z2 5-branch full | -0.499807 +/- 0.000127 | Reference |
| Z2 5-branch + LayerNorm | -0.530484 +/- 0.039809 | +0.030678/site; inconclusive |
| Z2 5-branch without the input multiplier | -0.499853 +/- 0.000051 | +0.000046/site; unsupported |
| Z2 5-branch + Marshall phase | -0.589086 +/- 0.001503 | +0.089280/site in 3/3 seeds; supported |

With only three seeds, the smallest possible two-sided exact sign-flip p-value
is 0.25, and all Holm-adjusted p-values are 1.0. “Supported” here refers only to
the finite-budget rule declared before the runs: at least 0.05/site paired mean
improvement, at least two improving seeds, and a diagnostic change in the
predicted direction. It is not a population-level significance claim.

## Main mechanism: the learned phase starts near an eigenstate and ends in a covariance trap

The square lattice has 100 spins and 200 nearest-neighbour bonds. At standard
initialization, the full Z2-EKAN model has almost uniform Born probabilities:
the mean log probability is close to `-100*log(2)`. Its amplitudes also begin
with almost the same phase. This is close to the ferromagnetic x-polarized
product state, whose energy is `+0.5/site`. It is an eigenstate, so its centered
local-energy covariance is zero even though it is the wrong, high-energy state.

The observed first-10 diagnostics reproduce this weak-force regime:

| Diagnostic | Five-branch full Z2 | + Marshall phase |
|---|---:|---:|
| Energy/site | +0.498461 | -0.503150 |
| Real local-energy SD/site | 0.000695 | 0.071923 |
| Mean absolute centered real local energy/site | 0.000545 | 0.057424 |
| Raw gradient L2 | 2.109 | 2.493 |
| Parameter update L2 | 0.0906 | 0.1086 |

Small random deviations eventually let the unmodified model leave `+0.5`, but
the tail diagnostics of all three five-branch full-Z2 seeds become strongly
consistent with a distribution dominated by the two globally spin-flipped
checkerboard Neel configurations. An approximately equal two-state Born
distribution would explain the observed mean log probability near `-log(2)`
under exact global Z2 invariance. A classical checkerboard configuration has

`E/N = (200 bonds / 100 sites) * (-1/4) = -0.5`.

The three base tails are therefore not merely close to the same numerical
value: their energy, effective-support proxy, and vanishing covariance force
are all consistent with a Z2-even classical Neel-state trap. Configurations and
staggered magnetization were not logged, so this identification remains a
strong inference rather than a direct configuration count. Exact-zero centered
signals and raw gradients occur during these trajectories, and their updates
401-500 have approximately zero mean slope.

The fixed Marshall factor changes sign under every nearest-neighbour exchange
of opposite spins on this bipartite lattice. It supplies the antiferromagnetic
phase relation before optimization, moves initialization away from `+0.5`,
keeps a broad probability distribution, and allows the off-diagonal exchange
terms to lower the energy below the classical `-0.5` limit. It is the only
ablation that changes the optimization basin consistently in all three seeds.

## Secondary and unsupported explanations

### Missing normalization is an early-conditioning problem, not a reliable cure

The pair-tied Z2 LayerNorm lowers first-10 energy by 0.029445/site and increases
the early centered local-energy signal, loss magnitude, and gradient norm. It
escapes the high-energy region earlier in all three seeds. Its paired endpoint
gains, however, are 0.075992, 0.015378, and 0.000663/site. Two seeds still enter
or revisit the `-0.5` concentration basin, so normalization is inconclusive as
an endpoint remedy and secondary to the phase structure.

### The paper's input multiplier is not the main endpoint hindrance

Replacing `x*[B(x), SiLU(x)]` with `[B(x), SiLU(x)]` changes the paired tail by
only 0.000046/site. All three seeds still converge to the same two-state Neel
trap. The multiplier can weaken early features, but removing it does not solve
the serious performance ceiling.

### Branch count and effective capacity are not the dominant cause

The full-Z2 one-branch arm has 25,626 effective parameters versus 28,804 for the
five-branch full-Z2 arm. It is stable and consistently reaches about -0.509,
but its 0.009336/site gain is below the unsupported threshold and it never
reaches -0.55. Reducing branch shape or capacity softens concentration without
removing the phase-related plateau.

### The branch-only drop-in has an additional numerical-stability problem

For seed 102, step 200 is finite. At step 201, mean sampled log probability
remains finite, while local energy, loss, gradients, and the parameter update
become nonfinite; mean sampled log probability becomes nonfinite at step 202.
This localizes the first recorded failure to local-energy construction before
the optimizer update, but the mean log-probability diagnostic alone cannot
identify the exact probability or phase tensor that fails. One plausible
model-specific path is an off-distribution connected recurrent coordinate
entering the fixed-grid EKAN activation `x*SiLU(x)`, followed by an extreme
amplitude ratio. That route remains a hypothesis rather than a proven cause.
The failure is not evidence that every full-Z2 EKAN variant is unstable; the
other Z2 arms are finite in all seeds.

## Comparison with the literal original B-spline TKAN-NQS

At 500 steps, it is not justified to say that the five-branch Z2-EKAN model is
universally worse than the original B-spline model. The original tail values
are -0.566433, -0.504953, and -0.285239, while the Z2 base is almost fixed at
-0.5. Thus the original wins seeds 101 and 102, but remains badly undertrained
in seed 103; the paired mean is dominated by that high variance. Its late
401-500 slope is still negative in all three seeds, whereas the Z2 base has
stalled at its wrong-basin plateau by step 500.

The correct conclusion is that the original has greater seed-dependent upside
and instability, while the unmodified five-branch Z2-EKAN has a reproducible
classical `-0.5` ceiling. Adding the exact Marshall phase removes that ceiling
and beats the original in all three paired seeds, but this is a physics-informed
model rather than a pure module-only comparison.

The unchanged original also evaluates log probability as `log(clip(softmax))`,
with a `1e-10` probability floor, while the Z2 arms use `log_softmax` without a
floor. These are equivalent away from the floor, but they can produce different
connected-state amplitude ratios near zero probability. Together with the
original branch's LayerNorm and ReLU-versus-EKAN workflow, this means the
original-versus-Z2 result is a matched training-protocol comparison, not a
strictly sublayer-only numerical comparison.

## Remaining untested factor

All performance arms use fixed spline grids because the previous recurrent
adaptive-grid diagnostic became nonfinite. This experiment therefore does not
identify whether a stable Z2-compatible grid-refit schedule would improve the
model. Fixed grids may contribute to conditioning and the branch-only
off-distribution failure, but the present data do not support assigning it a
causal rank.

## Reproducible artifacts

- `posthoc-failure-aware-analysis/analysis-output/analysis-report.md`: concise
  arm, contrast, and decision tables.
- `posthoc-failure-aware-analysis/analysis-output/numeric-summary.json`: full
  machine-readable results.
- `posthoc-failure-aware-analysis/analysis-output/declared-contrasts.csv`:
  paired differences, exact tests, intervals, and effect sizes.
- `posthoc-failure-aware-analysis/analysis-output/failure-summary.csv`: exact
  nonfinite-run boundary.
- `posthoc-failure-aware-analysis/analysis-output/analysis-provenance.json`:
  hashes for the frozen analyzer, post-hoc analyzer, source manifest, and every
  input artifact.
- `posthoc-failure-aware-analysis/analysis-output/figures/`: PDF, SVG, and PNG
  energy, endpoint, diagnostic, and failure figures.
