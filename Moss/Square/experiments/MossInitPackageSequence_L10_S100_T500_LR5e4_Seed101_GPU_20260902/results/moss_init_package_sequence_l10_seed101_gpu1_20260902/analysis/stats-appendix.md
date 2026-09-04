# Statistics appendix

- Independent training seeds per arm: 1.
- Fresh samples per checkpoint: 2,000, evaluated in chunks of 100.
- Chunks are computational batches, not replicates.
- Reported evaluation uncertainty: sample-level Monte Carlo standard error.
- No p-values, confidence intervals over training seeds, or significance claims.
- Training rows are correlated optimizer iterates and are not treated as n=500.
- Primary metric: fresh mean total local energy per site.
- Adjacent contrasts are conditional on the cumulative replacement order.
- Mechanism metrics: diagonal/off-diagonal energy, exact-Neel fraction, support
  diversity, reset attenuation, and candidate/update preactivation correlation.
