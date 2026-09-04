# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: 500 correlated states.
- Samples per update: 100.
- Fresh samples per checkpoint: 2000.
- Fresh error bars: sample-level Monte Carlo SE, not training-seed uncertainty.
- Inferential tests: none; one seed cannot support a between-branch p-value.
- Effect reporting: exact descriptive energy-component and support deltas.
- Initialization caveat: branch trainables and shared tensors match, but the
  initial branch-output RMS is recorded rather than artificially rescaled.
- Fresh full-energy delta divided by combined fixed-checkpoint Monte Carlo SE:
  312.6. This is not a training-seed test.
- Training-time ratio, MLP divided by KAN: 0.650.
