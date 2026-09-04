# Failure-aware analysis report

## Evidence status

The locked seven-arm analysis is not valid because 1 of 21 planned runs is nonfinite or incomplete. No run was retried, repaired, imputed, truncated, or replaced. The primary metric remains the mean energy per site over steps 491-500, and the paired unit remains the seed.

Six-arm statistics below are a post-hoc salvage analysis restricted to arms with all three finite planned seeds. The eligible arms are: original_bspline_1branch, z2_1branch_full, z2_5branch_full, z2_5branch_layernorm, z2_5branch_pure_basis, z2_5branch_marshall.

| Arm | Status | Finite/3 | Nonfinite | Incomplete | Trailing-10 energy/site, mean +/- SD |
|---|---|---:|---:|---:|---:|
| Original B-spline 1-branch | eligible | 3/3 | 0 | 0 | -0.452208361 +/- 0.147831095 |
| Z2 1-branch drop-in | not_evaluable | 2/3 | 1 | 0 | not evaluable |
| Z2 1-branch full | eligible | 3/3 | 0 | 0 | -0.509142663 +/- 0.001299947 |
| Z2 5-branch full | eligible | 3/3 | 0 | 0 | -0.499806501 +/- 0.000127136 |
| Z2 5-branch + LayerNorm | eligible | 3/3 | 0 | 0 | -0.530484070 +/- 0.039808548 |
| Z2 5-branch ungated basis | eligible | 3/3 | 0 | 0 | -0.499852670 +/- 0.000050723 |
| Z2 5-branch + Marshall | eligible | 3/3 | 0 | 0 | -0.589086464 +/- 0.001503164 |

## Declared paired contrasts

All 12 predeclared contrast slots are retained. 9 are evaluated and 3 are explicitly blocked. Internally, blocked slots use p=1 only for the 12-slot Holm calculation; their reported raw and adjusted p-values remain undefined.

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

## Predeclared mechanism decisions

| Hypothesis | Candidate | Reference | Decision | Reason |
|---|---|---|---|---|
| matched_branch_transform | original_bspline_1branch | z2_1branch_dropin | not_evaluable_due_nonfinite_or_incomplete_run | z2_1branch_dropin/seed_102=completed_nonfinite |
| original_vs_full_onebranch | original_bspline_1branch | z2_1branch_full | unsupported |  |
| branch_shape | z2_1branch_full | z2_5branch_full | unsupported |  |
| normalization | z2_5branch_layernorm | z2_5branch_full | inconclusive |  |
| input_multiplication | z2_5branch_pure_basis | z2_5branch_full | unsupported |  |
| initialization_sign | z2_5branch_marshall | z2_5branch_full | supported |  |
| symmetry_consistency | z2_1branch_full | z2_1branch_dropin | not_evaluable_due_nonfinite_or_incomplete_run | z2_1branch_dropin/seed_102=completed_nonfinite |

## Interpretation boundary

A completed-nonfinite run is a training-stability observation, not a numeric endpoint. It is not ranked as worst, removed with `nanmean`, carried forward from its last finite step, or replaced by a retry. Complete-arm comparisons do not establish the failed arm's performance.

Allowed wording: under the frozen protocol, the named run became nonfinite at its recorded first failure step, so the arm endpoint and every contrast involving it are not evaluable.

Forbidden wording: the failed arm is generally worse, universally unstable, or assigned an energy represented by NaN.
