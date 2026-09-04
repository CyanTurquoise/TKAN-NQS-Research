# Matched L6 training-curve analysis

## Analysis question

Under one fresh-start periodic L6 Heisenberg run with seed 101, 100 samples per
update, 100 updates, and Adam learning rate 5e-4, how do the H64 parityAffect RNN
and corrected five-branch H128 snake TKAN optimization trajectories compare?

## Descriptive findings

| Model | First E/site | Final E/site | Best E/site (step) | Last-10 mean | Final-first | Slope/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RNN H64 | 0.33073404 | -0.52282498 | -0.52691481 (98) | -0.50502407 | -0.85355902 | -0.00783107 |
| TKAN H128 | 0.47677056 | -0.06534080 | -0.08050937 (98) | -0.05797072 | -0.54211136 | -0.00670172 |

Within this single run, the lower last-ten mean belongs to **RNN H64**. This is
a descriptive one-seed result, not evidence of general model superiority.

## Claim candidates

- Claim:
  - Source evidence: complete 100-row training CSVs and matched protocol files.
  - Allowed wording: "In this seed-101 L6 100-step comparison, [reported model]
    reached the lower final/best/last-ten training energy."
  - Forbidden stronger wording: "The architecture generally outperforms the
    other model" or any significance claim.
  - Uncertainty: one seed; sequential points are correlated; ribbons show only
    within-update Monte Carlo error.
  - Next check: repeat the locked protocol across at least five seeds.
  - Decision: keep as a finite-budget diagnostic only.

## Interpretation boundary

Every energy point is computed from 100 on-policy configurations immediately
before that row's optimizer update; row 100 is after 99 completed updates and
before update 100. Hidden widths differ, while parameter counts
are within four percent. The TKAN uses the corrected five-branch batch layout;
it is not the earlier one-branch snake model.
