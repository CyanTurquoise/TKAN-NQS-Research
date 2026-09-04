# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: 500 correlated optimizer states.
- Samples per update: 100.
- Fresh samples per fixed checkpoint: 2000.
- Fresh error bars: sample-level Monte Carlo SE, not seed uncertainty.
- Inferential tests: none; one seed cannot support a between-model p-value.
- Effect reporting: exact descriptive energy-component and support deltas.
- Initialization caveat: trainables and shared tensors match exactly, but branch
  output distributions are not artificially rescaled.
- Fresh total-energy delta divided by combined checkpoint Monte Carlo SE: 0.60.
- Fresh off-diagonal-energy delta divided by combined component Monte Carlo SE:
  -5.55; this concerns two fixed checkpoints and is not training-seed inference.
