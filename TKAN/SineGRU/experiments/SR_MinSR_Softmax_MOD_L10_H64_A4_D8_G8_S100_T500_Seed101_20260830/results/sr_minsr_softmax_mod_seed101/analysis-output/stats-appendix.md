# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100.
- New arms: fixed learning rate 5e-4, damping 0.1, no momentum.
- SR solver: matrix-free CG with 250-iteration cap and float64 solve arithmetic.
- MinSR solver: dense 2Ns sample-space solve in float64.
- Inferential tests and confidence intervals: not valid with one seed.
- Optimizer tuning: intentionally not performed; this is a replacement-only test.
- Excluded run: one concurrent softmax-SR attempt stopped by SIGTERM after 40
  rows with no checkpoint; the completed standalone rerun is analyzed.
