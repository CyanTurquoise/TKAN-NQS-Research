# Statistical appendix

## Metric and direction

Primary metric: arithmetic mean of `energy_per_site` for training rows 491-500.
Lower is better. Timing is the sum of the 500 recorded `step_seconds` values;
the post-trace statistic excludes row 1 and reports the median.

## Descriptive results

| Family | Softmax last-10 E/site | MOD last-10 E/site | MOD - Softmax | Softmax time | MOD time | Time ratio |
|---|---:|---:|---:|---:|---:|---:|
| Moss H70 | -0.653369 | -0.541702 | +0.111667 | 43.57 s | 43.88 s | 1.007x |
| Option 5 H128 | -0.574497 | -0.497934 | +0.076563 | 93.34 s | 94.19 s | 1.009x |
| Best bare H128 | -0.649488 | -0.637128 | +0.012361 | 145.41 s | 148.51 s | 1.021x |

## Inferential status

- Independent run count: `n=1` per model/probability-map cell.
- Confidence intervals: not estimable from one seed.
- Significance tests: not valid and not performed.
- Effect sizes across seeds: not estimable.
- Multiple-comparison correction: not applicable because no inferential tests
  were performed.
- The 500 training rows are serially dependent and were not treated as 500
  replicates.

## Integrity checks

- Six training CSVs contain exactly 500 sequential rows.
- All required numeric columns are finite.
- All three MOD protocols declare the exact equation and no epsilon/clipping.
- Softmax parent files match their locked SHA-256 values.
- Result summaries reproduce the CSV-derived first, final, best, last-10,
  last-20, and summed-time values to absolute tolerance `1e-9`.

## Fallacy scan

- Pseudoreplication: blocked by using seeded runs, not steps, as units.
- Causal overreach: bounded to the exact output-map change under this protocol.
- Best-run selection: primary conclusions use last-10 endpoints, not isolated
  minima.
- Generalization: blocked beyond these models, seed, optimizer, and budget.
- Paper-transfer overreach: blocked because the paper's preliminary VMC route
  used SR and selected Gaussian-initialization regimes.
