# Original Moss periodic L10 one-seed diagnostic

This is the byte-identical original `Moss/Square` periodic MDPeriodic model,
run with `H=69`, a learned complex phase, and Marshall, U(1), C4v, and spin
parity all disabled. Each of 500 Adam updates used 100 fresh autoregressive
samples at a constant learning rate of 5e-4.

| Metric | Value |
| --- | ---: |
| Trainable parameters | 58,654 |
| First sampled energy/site | 0.4624475479 |
| Final sampled energy/site | -0.4884227371 |
| Best sampled energy/site | -0.4916175842 (step 481) |
| Last-10 mean energy/site | -0.4875913467 |
| Last-50 mean energy/site | -0.4866617676 |
| Last-50 SD across steps | 0.0020969095 |
| Recorded optimizer-step time | 42.830 s (0 min 42.8 s) |
| Full `train_` call time | 45.087 s (0 min 45.1 s) |
| First traced step | 16.717 s |
| Median later step | 0.052 s |
| GPU | NVIDIA GeForce RTX 4090 D |

This is a finite-budget trajectory for one seed. Sequential training rows are
correlated, the ribbon is within-step Monte Carlo SEM rather than seed
uncertainty, and no independent post-checkpoint evaluation was performed.
