# LayerNorm Z2-EKAN TKAN-NQS diagnostic

The unchanged five-branch LayerNorm Z2-EKAN model was run at L=10, H=128,
seed 101 with 100 samples per update, 500 Adam updates, constant learning rate
5e-4, periodic boundaries, full-batch local energy, and no Marshall phase.

| Metric | Value |
|---|---:|
| Final E/site | -0.5765058899 |
| Best E/site | -0.5860982895 (step 469) |
| Last-10 mean E/site | -0.5756541939 |
| Recorded training time | 376.677 s |
| Raw / effective parameters | 57,648 / 28,824 |

This is a one-seed finite-budget diagnostic. Sequential rows are correlated,
and no independent post-checkpoint evaluation was performed.
