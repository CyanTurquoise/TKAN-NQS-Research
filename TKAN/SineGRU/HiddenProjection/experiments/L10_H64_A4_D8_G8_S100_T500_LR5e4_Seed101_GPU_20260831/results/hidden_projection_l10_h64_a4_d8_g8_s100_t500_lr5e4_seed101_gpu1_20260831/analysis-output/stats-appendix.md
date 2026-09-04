# Statistical appendix

- Independent seeds per model: 1.
- Sequential rows per model: 500 correlated optimizer states.
- Monte Carlo samples per update: 100.
- Primary metric: last-10 mean training energy/site; lower is better.
- HiddenProjection minus parent primary difference: `+0.0013711205/site`.
- Figure 1 ribbon: within-step local-energy SEM, not between-seed uncertainty.
- Rows filtered, removed, or downsampled: none.
- Protocol and source hash validation: passed.
- Finite-value and monotonic-timing validation: passed.
- Inferential tests: not performed because n=1 independent seed per model.
- Between-seed standard deviation, confidence interval, p-value, and effect
  size: not identifiable from this design.
- The reported last-50 across-step SD is descriptive optimizer-trajectory
  fluctuation and must not be interpreted as run-to-run uncertainty.
- HiddenProjection step 315 combines
  E/N=-0.583307 with a
  within-step local-energy SD of
  0.883032/site and is
  treated as a noisy training row rather than a validated minimum.
- Independent post-checkpoint evaluation: not performed.
