# Statistics appendix

- Independent training seeds per arm: 1.
- Training updates per arm: 500 correlated optimizer states.
- Samples per training update: 100.
- Fresh samples per fixed checkpoint: 2000.
- Fresh error bars: sample-level Monte Carlo SE, not training-seed uncertainty.
- Inferential tests: none; one training seed cannot support a between-objective p-value or confidence interval.
- Effect reporting: exact descriptive component, support, ratio, and phase deltas.
- Missing evidence: paired multi-seed replication.
