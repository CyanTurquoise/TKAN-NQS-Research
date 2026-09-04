# Statistics appendix

## Predeclared comparison

- Primary metric: trailing-10 mean energy per site, lower is better.
- Paired unit: seed, n=3 pairs per contrast.
- Contrasts: drop-in Z2 EKAN minus option 5; full Z2 EKAN minus option 5.
- Multiplicity family: two primary contrasts, Holm adjustment applied.
- Effect sizes: paired mean difference in energy/site, paired Cohen dz, and matched-pairs sign effect `(lower-energy wins - higher-energy losses) / nonzero pairs`.

## Descriptive statistics

| Arm | Raw trainable parameters | Effective parameters | Trailing-10 energy/site, mean +/- SD | Final energy/site, mean +/- SD | Training time (s), mean +/- SD |
|---|---:|---:|---:|---:|---:|
| Option 5 baseline | 57828 | 57828 | -0.5173958473 +/- 0.0386344655 | -0.5210794703 +/- 0.0462015002 | 38.868 +/- 0.191 |
| Drop-in Z2 EKAN | 57608 | 56978 | -0.1214821609 +/- 0.0198822362 | -0.1279551252 +/- 0.0245561447 | 124.205 +/- 0.176 |
| Full Z2 EKAN | 57608 | 28804 | -0.2589245205 +/- 0.1529664199 | -0.2744939264 +/- 0.1628618674 | 142.218 +/- 0.872 |

## Paired statistics

| Contrast | Paired mean delta | SD of paired delta | Cohen dz | Sign effect | Exhaustive bootstrap 95% interval | Wins / 3 | Exact sign-flip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dropin_z2_ekan - baseline | 0.3959136864 | 0.0210200276 | 18.835070 | -1.000000 | [0.3805349108, 0.4128835394] | 0 | 0.250000 | 0.500000 |
| full_z2_ekan - baseline | 0.2584713268 | 0.1153027087 | 2.241676 | -1.000000 | [0.1651941636, 0.3400353401] | 0 | 0.250000 | 0.500000 |

The exact test enumerates all 2^3 sign assignments of each paired-difference vector and reports the two-sided fraction whose absolute mean is at least the observed absolute mean. The interval enumerates all 3^3 ordinary size-three bootstrap resamples and takes the 2.5th and 97.5th percentiles.

Paired Cohen dz divides the paired mean difference by the sample SD of the three differences. It is included to make the standardized effect explicit, but is highly unstable at n=3. The sign effect ranges from +1 (all pairs favor the new arm because its energy is lower) to -1 (all pairs favor the baseline); it discards difference magnitude.

## Assumptions and limits

- Seed labels are paired across arms because every arm uses the same seeds and protocol.
- No normality-based test is used; three differences cannot diagnose a sampling distribution reliably.
- The 200 training steps are repeated observations within a run and are not treated as 200 replicates.
- The exact test has a minimum attainable two-sided p-value of 0.25 for three nonzero pairs.
- Paired Cohen dz is dominated by the SD estimate from only three differences and must not be generalized.
- Holm-adjusted p-values address only the two declared baseline contrasts.
- The exhaustive bootstrap interval is highly discrete and should not be treated as precise uncertainty quantification.
- Best energy and final energy are secondary descriptive metrics; no additional hypothesis tests are attached to them.
- Runtime is wall-clock evidence from these executions, not a hardware-independent complexity result.
- Capacity is a design consequence and a comparison confound: raw trainable tensors include projected redundant coordinates, while effective parameter counts report the equivariant subspace dimension.

## Numerical and artifact QA

- Expected run count: 9; observed run count: 9.
- Expected rows per run: 200; observed rows per run: 200.
- Samples per step: 100.
- Periodic nearest-neighbor bonds per sample: 200.
- Connected configurations evaluated together per step: 20,000.
- Optimizer: Adam, learning rate 0.0005.
- Gradient rule: elementwise clipping to [-10, 10].
- J1=1 and J2=0.
- Restored checkpoints: 9 of 9.
- All restored checkpoint scores were finite.
- Maximum trained full-model Z2 log-probability error: `2.2888184e-5`.
- Maximum trained full-model Z2 complex-log-wavefunction error: `1.1444092e-5`.
- Declared float32 Z2 verification tolerance: `3e-5`.
