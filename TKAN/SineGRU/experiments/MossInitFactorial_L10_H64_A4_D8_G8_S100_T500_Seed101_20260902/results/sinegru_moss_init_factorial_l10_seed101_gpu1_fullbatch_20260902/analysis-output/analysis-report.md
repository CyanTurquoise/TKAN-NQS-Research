# SineGRU Moss-compatible initialization factorial

## Answer

Under the locked seed-101 finite-budget protocol, the arms with fresh
evaluation energy below -0.55 E/N were: none.

The full compatible Moss initialization did not rescue SineGRU from the
Neel-like basin. Relative to native initialization, it changed fresh energy by
only -0.00027582 E/N, while retaining
95.55% exact-Neel samples and an off-diagonal
contribution of only -0.00038009 E/N.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Off-diagonal E/N | Exact Neel | Unique fraction |
|---|---:|---:|---:|---:|---:|
| Native recurrent + native heads | -0.49939790 | -0.49919936 +/- 0.00009142 | -0.00004437 | 0.959 | 0.010 |
| Moss recurrent + native heads | -0.49953217 | -0.49919099 +/- 0.00011220 | -0.00042096 | 0.941 | 0.011 |
| Native recurrent + Moss heads | -0.50031251 | -0.49947941 +/- 0.00009511 | -0.00032936 | 0.960 | 0.012 |
| Moss recurrent + Moss heads | -0.49925127 | -0.49947518 +/- 0.00019715 | -0.00038009 | 0.956 | 0.007 |

## Factorial contrasts

Negative energy differences favor the Moss-derived setting:

- Moss recurrent effect with native heads (B-A):
  +0.00000837 E/N.
- Moss recurrent effect with Moss heads (D-C):
  +0.00000423 E/N.
- Moss head effect with native recurrent paths (C-A):
  -0.00028005 E/N.
- Moss head effect with Moss recurrent paths (D-B):
  -0.00028419 E/N.
- Full compatible Moss package (D-A):
  -0.00027582 E/N.
- Interaction:
  -0.00000414 E/N.

## Initialization contract

The intervention uses a fresh, untrained original Moss H64 model. No trained
Moss checkpoint is loaded. Candidate/update hidden slices, their biases,
Wmerge, and compatible Dense heads are mapped exactly. Every SineKAN-specific
tensor remains at the native SineGRU initialization and is bitwise paired
across all four arms.

## Claim candidates

- Claim:
  The full compatible Moss initialization changed fresh seed-101 energy by
  -0.00027582 E/N relative to the
  native initialization.
  - Source evidence: 2,000 fresh samples per fixed checkpoint, complete
    500-update training curves, and exact initialization pairing tests.
  - Allowed wording: descriptive effect within seed 101 and this finite budget.
  - Forbidden stronger wording: statistically significant or seed-robust
    improvement, or proof that initialization is the unique cause.
  - Uncertainty: one independent training seed.
  - Next check: repeat the decision-changing arms across paired seeds.
  - Decision: keep as a controlled single-seed initialization result.

## Evidence boundary

The 2,000 samples per checkpoint estimate Monte Carlo uncertainty for fixed
trained models. They are not 2,000 independent training replicates. Training
rows are correlated optimizer states, so no p-value or between-seed confidence
interval is valid.
