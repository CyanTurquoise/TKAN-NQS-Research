# Statistical appendix

- Primary metric: energy per site; lower is better.
- Experimental unit: independently initialized seed-level run.
- Seed-level sample size: `n=1` per arm.
- Training rows: 200 per arm; retained in full with no exclusions.
- Inferential tests: none. Training steps are not treated as independent samples.
- Across-seed uncertainty: unavailable.
- Descriptive effect: position-minus-former last-10 mean energy/site
  `+0.09782290`.
- Within-trajectory last-10 SDs: former
  `0.00723117`, position
  `0.00630541`. These are trajectory
  fluctuations, not standard errors of model performance.
- Multiple-comparison correction: not applicable; one predeclared contrast.
