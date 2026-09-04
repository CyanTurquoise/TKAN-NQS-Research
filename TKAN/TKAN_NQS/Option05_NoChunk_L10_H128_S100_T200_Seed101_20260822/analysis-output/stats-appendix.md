# Statistical appendix

- Independent runs: one per implementation.
- Seed: 101 for both runs.
- Training rows: 200 per run; these are not independent replicates.
- Samples per update: 100.
- Metric direction: lower energy/site is better; lower time is faster.
- No p-value, confidence interval across runs, or standardized effect size is reported.
- Last-10 SD across rows, chunked: 0.00750731.
- Last-10 SD across rows, full batch: 0.00723117.
- The two runs use the same model definition, hyperparameters, and seed but draw
  separate stochastic samples; row-wise differences are not treated as paired tests.
