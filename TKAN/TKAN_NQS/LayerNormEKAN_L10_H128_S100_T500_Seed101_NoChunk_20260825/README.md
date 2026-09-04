# LayerNorm Z2-EKAN TKAN-NQS matched test

This isolated experiment imports the existing `z2_5branch_layernorm` model
without modifying it. The model has five `4 -> 8` Z2-EKAN branches with gated
cubic B-spline plus SiLU bases and trainable adjacent-pair-tied Z2 LayerNorm.
The recurrent maps, branch aggregation, probability head, and learned phase
head are projected for full global-spin-flip Z2 equivariance.

The run uses the same periodic 10 x 10 nearest-neighbour antiferromagnetic
Heisenberg setup as the matched B-spline/SineKAN tests: H=128, seed 101, 100
samples per update, 500 Adam updates, constant learning rate 5e-4, full-batch
local energy, and no Marshall phase, U(1), C4v, or orbit averaging. The fixed
EKAN grid is not updated during training.

The model has 57,648 stored trainable variables and 28,824 independent effective
degrees of freedom after the equivariant projections. The run writes a flushed
per-step CSV, protocol, result summary, log, checkpoint, energy figure, timing
figure, and figure QA records. There is no retry, resume, fallback, or final
independent evaluation.
