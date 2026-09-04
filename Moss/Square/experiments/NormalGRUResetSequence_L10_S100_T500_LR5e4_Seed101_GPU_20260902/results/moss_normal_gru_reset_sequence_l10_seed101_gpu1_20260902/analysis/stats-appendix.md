# Statistics appendix

- Independent seeds per arm: 1.
- Samples per optimizer step: 100 autoregressive samples.
- Center shown in the raw trajectory: per-step Monte Carlo mean local energy.
- Raw-band spread in Figure 1: within-step standard error, computed as the saved
  local-energy standard deviation divided by sqrt(100). It is not seed-to-seed
  uncertainty.
- Smoothed trajectory: trailing arithmetic mean of 10 consecutive optimizer rows.
- Tail variability in numeric summaries: population standard deviation across
  the final 50 correlated optimizer rows.
- Inferential tests and confidence intervals: none; they are not justified by a
  one-seed sequence.
- Baseline: original Moss MDPeriodic H=70 under the same fresh-run protocol.
- Classical reference: square-lattice Neel product state E/N = -0.5 for J=1.
- Train/validation/test split: not applicable to variational Monte Carlo.
