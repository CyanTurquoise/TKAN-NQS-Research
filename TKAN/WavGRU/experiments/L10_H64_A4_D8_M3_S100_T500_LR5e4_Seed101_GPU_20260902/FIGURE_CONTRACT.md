# Figure contract

- Core conclusion: Under the locked one-seed L10 protocol, show whether the
  parameter-matched Morlet WavGRU escapes or remains near the classical Neel
  energy while recording its full training-time cost.
- Figure archetype: quantitative grid.
- Target output: auditable scientific diagnostic, Python/matplotlib only.
- Final size: single-column-compatible 7.0-inch working width.
- Panel map: energy/site versus step; energy/site versus cumulative seconds;
  step time versus step; matched WavGRU/SineGRU comparison.
- Hero evidence: complete 500-row WavGRU energy trajectory with a trailing
  10-step mean and the classical `E/N=-0.5` reference.
- Validation evidence: synchronized time-axis view and source-validated parent
  curve.
- Controls: saved parent SineGRU run under the same physics/optimizer/sampling
  conditions.
- Statistics: within-step local-energy SEM only; one seed gives no between-seed
  uncertainty or inferential test.
- Source data: unfiltered `training.csv`, `protocol.json`, and `result.json`.
- Reviewer risk: training rows are correlated, the first step includes graph
  tracing, and no independent post-checkpoint evaluation is performed.
