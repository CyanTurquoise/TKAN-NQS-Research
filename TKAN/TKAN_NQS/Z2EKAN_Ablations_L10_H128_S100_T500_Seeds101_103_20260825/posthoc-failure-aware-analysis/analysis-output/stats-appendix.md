# Statistics appendix

## Contract

- Primary metric: trailing-10 mean energy per site; lower is better.
- Unit: paired seed; n=3 for every evaluated contrast.
- Eligible arms: 6 of 7.
- Evaluated contrasts: 9 of 12.
- Multiple comparisons: Holm over all 12 declared slots; blocked slots are not reported as tests.
- Descriptives: mean +/- sample SD and exhaustive 27-resample percentile intervals.
- Paired effects: raw delta, improvement, Cohen dz, matched-pairs sign effect, wins/losses/ties, and exact two-sided sign-flip p-value.
- No normality-based test is used because n=3 cannot diagnose normality.
- Training steps are autocorrelated diagnostics, not independent replicates.

## Arm validity and endpoints

| Arm | Status | Finite/3 | Nonfinite | Incomplete | Trailing-10 energy/site, mean +/- SD |
|---|---|---:|---:|---:|---:|
| Original B-spline 1-branch | eligible | 3/3 | 0 | 0 | -0.452208361 +/- 0.147831095 |
| Z2 1-branch drop-in | not_evaluable | 2/3 | 1 | 0 | not evaluable |
| Z2 1-branch full | eligible | 3/3 | 0 | 0 | -0.509142663 +/- 0.001299947 |
| Z2 5-branch full | eligible | 3/3 | 0 | 0 | -0.499806501 +/- 0.000127136 |
| Z2 5-branch + LayerNorm | eligible | 3/3 | 0 | 0 | -0.530484070 +/- 0.039808548 |
| Z2 5-branch ungated basis | eligible | 3/3 | 0 | 0 | -0.499852670 +/- 0.000050723 |
| Z2 5-branch + Marshall | eligible | 3/3 | 0 | 0 | -0.589086464 +/- 0.001503164 |

## Paired results

| Contrast | Status | Improvement | Wins/3 | Exact p | Holm p (12 slots) | Reason |
|---|---|---:|---:|---:|---:|---|
| z2_1branch_dropin - original_bspline_1branch | not_evaluable | not evaluable | not evaluable | not evaluable | not evaluable | z2_1branch_dropin/seed_102=completed_nonfinite |
| z2_1branch_full - original_bspline_1branch | evaluated | 0.056934302 | 2 | 0.7500 | 1.0000 |  |
| z2_5branch_full - original_bspline_1branch | evaluated | 0.047598139 | 1 | 1.0000 | 1.0000 |  |
| z2_5branch_layernorm - original_bspline_1branch | evaluated | 0.078275709 | 3 | 0.2500 | 1.0000 |  |
| z2_5branch_pure_basis - original_bspline_1branch | evaluated | 0.047644309 | 1 | 1.0000 | 1.0000 |  |
| z2_5branch_marshall - original_bspline_1branch | evaluated | 0.136878103 | 3 | 0.2500 | 1.0000 |  |
| z2_1branch_dropin - z2_5branch_full | not_evaluable | not evaluable | not evaluable | not evaluable | not evaluable | z2_1branch_dropin/seed_102=completed_nonfinite |
| z2_1branch_full - z2_5branch_full | evaluated | 0.009336163 | 3 | 0.2500 | 1.0000 |  |
| z2_5branch_layernorm - z2_5branch_full | evaluated | 0.030677569 | 3 | 0.2500 | 1.0000 |  |
| z2_5branch_pure_basis - z2_5branch_full | evaluated | 0.000046169 | 2 | 0.7500 | 1.0000 |  |
| z2_5branch_marshall - z2_5branch_full | evaluated | 0.089279963 | 3 | 0.2500 | 1.0000 |  |
| z2_1branch_full - z2_1branch_dropin | not_evaluable | not evaluable | not evaluable | not evaluable | not evaluable | z2_1branch_dropin/seed_102=completed_nonfinite |

## Failure accounting

`run-validity.csv` contains all 21 planned units. `failure-summary.csv` records the finite prefix, first nonfinite step and fields, per-field first failure, artifact completion, and last finite energy for each failed unit. Failed-arm aggregate endpoint statistics are null.
