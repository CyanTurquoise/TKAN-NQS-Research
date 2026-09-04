# Statistics appendix

- Independent seeds per architecture: 1.
- Samples per optimizer step: 100 autoregressive samples.
- Raw trajectory center: per-step Monte Carlo mean local energy.
- Figure 1 bands: within-step local-energy SEM, not seed uncertainty.
- Smoothed trajectory: trailing arithmetic mean of 10 optimizer rows.
- Tail spread: population standard deviation over 50 correlated rows.
- Inferential tests and confidence intervals: none.
- Baseline: source-verified fresh Moss MDPeriodic H70 seed-101 run reused from
  the immediately preceding matched protocol.
- Classical reference: Neel product-state E/N = -0.5 at J=1.
- Train/validation/test split: not applicable to variational Monte Carlo.
