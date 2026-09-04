# SineGRU one-seed L10 training diagnostic

This run tests the periodic `PeriodicSineGRUNQS` with H=64, A=4, D=8, G=8,
five SineKAN branches, a learned complex phase, and no Marshall/U(1)/C4v/parity
constraint. It uses 100 samples for each of
500 Adam updates at learning rate 0.0005.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | 0.0157807434 |
| Final sampled energy/site | -0.5000183487 |
| Best sampled energy/site | -0.5166176605 (step 401) |
| Last-10 mean energy/site | -0.4997217293 |
| Last-50 mean energy/site | -0.4994587517 |
| Last-50 SD across correlated steps | 0.0004255243 |
| Recorded training time | 157.967 s (2 min 38.0 s) |
| First traced step | 82.504 s |
| Median later step | 0.151 s |
| Trainable parameters | 56,540 |
| GPU | NVIDIA GeForce RTX 4090 D |

## Claim candidates

- Claim: Under this exact one-seed finite-budget protocol, the energy trajectory
  moved from 0.015781 to a last-10 mean of
  -0.499722 per site.
  - Source evidence: all 500 rows in `training.csv` and Figure 1.
  - Allowed wording: descriptive result for seed 101 only.
  - Forbidden stronger wording: statistically significant improvement or
    superiority over Moss/Option 5.
  - Uncertainty: no independent seed replication or post-checkpoint evaluation.
  - Next check: repeat matched seeds and evaluate fresh checkpoint samples.
  - Decision: keep as a finite-budget diagnostic.
