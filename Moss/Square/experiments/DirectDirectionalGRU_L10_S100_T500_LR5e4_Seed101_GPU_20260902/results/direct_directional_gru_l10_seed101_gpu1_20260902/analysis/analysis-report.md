# Direct-directional GRU tests: validated result

## Outcome

Restoring separate direct projections from all four directional states did not
restore finite-budget escape from the classical Neel basin. Under the locked
L=10, 100-sample, 500-update, seed-101 protocol, the direct H70 arm ended with a
last-10 mean of **-0.4928008232 E/N**, and the
near-budget H60 arm ended at **-0.4928438492 E/N**.
The reused fresh Moss H70 control reached
**-0.6528587494 E/N**.

The result rules out the shared merge-first bottleneck as a sufficient
explanation for the earlier conventional-GRU failure in this seed. It does not
show that directional projections are irrelevant: the direct cell still adds a
reset gate, applies it to every directional state before the candidate, and uses
different initialization/tensor organization from Moss.

## Validated numerical summary

| Arm | Parameters | Final E/N | Best sampled E/N | Last-10 E/N | Last-50 E/N | Recorded time (s) | Steady median (s/step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Moss (H=70) | 60,344 | -0.6504051971 | -0.6595985413 | -0.6528587494 | -0.6546541092 | 43.289 | 0.0523 |
| Direct GRU (H=70) | 80,574 | -0.4940900421 | -0.4958144379 | -0.4928008232 | -0.4924816422 | 55.313 | 0.0709 |
| Direct GRU (H=60) | 59,464 | -0.4943362808 | -0.4947329712 | -0.4928438492 | -0.4922494621 | 51.129 | 0.0626 |


## Comparison boundaries

- H70 is hidden-width matched but has
  +20,230 parameters
  (+33.52%)
  relative to Moss.
- H60 is near-budget matched at
  -880 parameters
  (-1.46%)
  but changes hidden width.
- At equal H70, the direct arm's last-10 mean differs from the prior merge-first
  arm by
  +0.0009928169
  E/N; neither crossed below -0.5 in any saved training row.
- The Moss comparator is the source-verified fresh seed-101 process from the
  immediately preceding experiment, not a new independent replicate.
- Each architecture has one seed. Training rows are correlated optimizer
  iterates; tail standard deviations are not confidence intervals.
- No independent post-checkpoint evaluation was performed. Row k is sampled
  before update k, and first-step timing includes graph tracing.

## Mechanistic implication

The clean next factor is the reset operation itself. An exact Moss-initialized
arm with a neutral, gradually activated reset path would separate reset dynamics
from directional routing and initialization. The current data do not justify
claiming that the reset gate is definitively causal, only that direct routing
did not rescue this reset-bearing cell under the tested budget.
