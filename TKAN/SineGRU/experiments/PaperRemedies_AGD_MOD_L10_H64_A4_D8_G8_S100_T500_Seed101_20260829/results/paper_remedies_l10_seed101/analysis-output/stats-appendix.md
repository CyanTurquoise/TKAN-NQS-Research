# Statistical appendix

- Independent seeds per arm: 1.
- Sequential rows per arm: 500 correlated optimizer states.
- Samples per update: 100 raw ancestral draws.
- Primary descriptive metric: last-10 ordinary sampled energy/site.
- Supporting metrics: last-50 mean, entropy proxy, checkpoint connected-state
  ratio, off-diagonal energy, exact Néel fraction, and runtime.
- Inferential tests, confidence intervals, and architecture-level effect sizes:
  not valid with one seed per arm.
- AGD paper-scale mismatch: this adaptation uses 100 draws rather than the
  paper's compressed 1e12 nominal draws.
- MOD scope mismatch: this test uses 2D periodic Adam with unchanged Glorot
  initialization; the paper's MOD VMC evidence is preliminary and regime-specific.
