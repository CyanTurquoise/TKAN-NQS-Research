# Option-5 signed-tanh candidate ablation

This copy-on-write experiment tests one diagnosed reason for the bare TKAN-NQS
plateau: the main cell candidate is nonnegative in the paper-faithful TensorFlow
path. Only `sigmoid(candidate_preactivation)` is replaced by
`tanh(candidate_preactivation)`.

Everything else is locked to the completed wide-SineKAN baseline: periodic L10
nearest-neighbour Heisenberg model, H128, five `4 -> 8` SineKAN branches, learned
complex phase, no Marshall/U(1)/C4v/spin parity, 100 samples per update, 500 Adam
updates, constant learning rate `5e-4`, seed 101, elementwise gradient clipping,
and one full all-sample/all-bond local-energy call. No chunking, retry, resume,
fallback, or independent final evaluation is present.

Primary metric: last-10 mean training energy per site. The variant must beat
`-0.5744965286` to improve on its parent and `-0.6533686981` to satisfy the bare
stage-1 Moss gate.
