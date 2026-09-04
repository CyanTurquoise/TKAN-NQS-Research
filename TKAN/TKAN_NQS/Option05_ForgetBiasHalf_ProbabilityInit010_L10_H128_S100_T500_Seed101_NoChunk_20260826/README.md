# Option-5 half forget bias with 0.10 probability initialization

This copy-on-write arm performs one interaction-aware but still single-factor
test. It starts from the successful `+0.5` forget-bias winner and changes only
the Dense probability-head kernel initialization scale from `0.12` to `0.10`.

The `0.10` scale was the second-best value in the completed probability-scale
screen before the forget-bias change. This arm asks whether the improved memory
dynamics shifts the scale optimum. All recurrence equations, spatial paths,
SineKAN branches, phase logic, trainable parameter shapes, optimizer, and
full-batch no-chunk VMC protocol remain unchanged.

The model has 60,475 parameters. It uses the periodic 10 x 10 Heisenberg model,
H=128, seed 101, 100 samples per call, 500 Adam calls, constant learning rate
`5e-4`, learned complex phase, and no Marshall/U(1)/C4v/Z2 constraints.

Only focused CPU tests are run during creation. The 500-step GPU experiment is
not launched.
