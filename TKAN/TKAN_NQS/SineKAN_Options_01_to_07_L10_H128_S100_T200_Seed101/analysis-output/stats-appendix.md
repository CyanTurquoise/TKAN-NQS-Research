# Statistical appendix

## Design and unit of analysis

- Models/options: 7 prespecified structural options.
- Independent run count: one seed (`101`) per option.
- Training observations: 200 ordered rows per option, 1,400 rows total.
- Samples per update: 100.
- Primary recorded metric: mean local energy per site; lower is better.
- Repeated rows from one optimizer trajectory are autocorrelated and are not treated as independent experimental units.

## Reported descriptive quantities

- First, row-200, minimum, and row-200 minus row-1 energy per site.
- Trailing-10-row mean and population SD across those ten temporally ordered rows.
- Within-update Monte Carlo SEM, computed as `energy_std_per_site / sqrt(100)`.
- Mean step time and total recorded training time.

The trailing-10 SD describes short-window trajectory fluctuation; it is not seed variability. The Monte Carlo SEM describes the sampled local-energy mean within one update; it is not a confidence interval for an option's expected training performance.

## Inferential-statistics boundary

No null-hypothesis test, p-value, standardized effect size, multiple-comparison correction, or across-seed confidence interval was computed. With one seed per option, those quantities would not have the requested independent replication unit.

## Exact descriptive rows

| Option | Last-10 SD across rows | Final within-update MC SEM | Mean step seconds |
|---|---:|---:|---:|
| option_01_independent_init | 0.00864376 | 0.00708395 | 63.2641 |
| option_02_wide_spline | 0.00736517 | 0.00293857 | 58.6027 |
| option_03_sine_phase_head | 0.01381286 | 0.00751529 | 63.4132 |
| option_04_shallow_sine | 0.00972526 | 0.00816095 | 14.0673 |
| option_05_wide_sine | 0.00750731 | 0.00587991 | 14.8215 |
| option_06_hybrid | 0.00333960 | 0.00246511 | 28.0389 |
| option_07_deep_sine | 0.00623179 | 0.00531186 | 23.3932 |

## Required next evidence

Use multiple predeclared seeds with the same protocol and treat the seed-level endpoint or predeclared tail summary as the comparison unit before making general performance claims.
