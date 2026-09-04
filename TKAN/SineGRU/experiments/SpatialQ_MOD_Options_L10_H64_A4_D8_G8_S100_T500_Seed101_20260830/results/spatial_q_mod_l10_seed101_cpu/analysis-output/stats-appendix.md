# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100.
- Inferential tests, confidence intervals, and between-seed effect sizes: not valid.
- Primary descriptive metric: last-10 ordinary sampled energy/site.
- Supporting metrics: last-50 mean/SD, checkpoint energy, off-diagonal energy,
  connected amplitude ratio, exact Néel fraction, entropy proxy, and runtime.
- No clipping, epsilon, NaN repair, fallback, U1, Marshall, C4v, or parity was used.
- The three spatial-q timings are CPU-to-CPU comparable. The prior control timing
  is GPU-derived and excluded from timing conclusions.
