# Statistical appendix

- Runs/seeds per model: 1.
- Sequential observations per run: 100 correlated optimizer updates.
- Metric: stochastic mean local energy per lattice site; lower is better.
- Samples per observation: 100 on-policy configurations.
- Ribbon: local-energy standard error `std/sqrt(100)` within one update.
- Inferential test: none. A one-seed trajectory does not support a valid
  architecture-level significance test.
- Multiple-comparison correction: not applicable.
- Parameter counts: RNN 50,564; TKAN 52,438 (+3.71%).

| Model | Last-10 step mean ± step SD | Mean within-update MC SEM | Training time | Post-trace seconds/update |
| --- | ---: | ---: | ---: | ---: |
| RNN H64 | -0.50502407 ± 0.01538189 | 0.01001410 | 322.14 s | 0.871 |
| TKAN H128 | -0.05797072 ± 0.01522928 | 0.00844786 | 835.03 s | 7.108 |

The step SD describes variation across the last ten correlated updates; it is
not a seed-level uncertainty estimate.
