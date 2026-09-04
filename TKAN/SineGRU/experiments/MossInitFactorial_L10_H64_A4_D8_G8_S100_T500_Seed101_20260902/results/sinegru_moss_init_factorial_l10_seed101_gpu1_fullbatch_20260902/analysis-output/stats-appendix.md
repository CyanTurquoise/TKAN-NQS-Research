# Statistical appendix

- Independent training seeds per arm: 1 (seed 101).
- Fresh samples per checkpoint: 2000.
- Fresh evaluation batching: one full 2,000-sample by 200-bond batch per arm.
- Primary metric: fresh mean total local energy per site; lower is better.
- Uncertainty: sample-level Monte Carlo standard error for each fixed
  checkpoint.
- Sequential training rows: 500 correlated optimizer states per arm.
- Inferential tests: none; n=1 training seed makes significance tests invalid.
- Between-seed effect size or confidence interval: not estimable.
- Rows excluded or downsampled: none.
- Multiple comparisons: factorial contrasts are descriptive and untested.
