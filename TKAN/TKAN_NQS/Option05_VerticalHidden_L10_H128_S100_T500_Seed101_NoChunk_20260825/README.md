# Option-5 causal vertical-hidden ablation

This copy-on-write experiment tests the strongest diagnosed architectural reason
for the bare TKAN-NQS plateau: its one-dimensional snake recurrence lacks a direct
state path from the causal lattice neighbour above.

The only change is a parameter-free addition of that stored vertical hidden vector
to the ordinary chain hidden vector before the unchanged Option-5 TKAN cell. The
cell state, branch states, previous-spin input, five `4 -> 8` SineKAN branches,
heads, phase convention, and all weights remain the same. Parameter count remains
57,828.

The production setup is the same bare full-batch protocol: periodic L10
nearest-neighbour Heisenberg model, H128, seed 101, 100 samples per update, 500
Adam updates, constant learning rate `5e-4`, learned complex phase, no Marshall or
other symmetry constraint, and no chunk/retry/resume/fallback path.

Primary metric: last-10 mean training energy/site. The model must beat
`-0.5744965286` to improve its parent and `-0.6533686981` to complete stage 1.
