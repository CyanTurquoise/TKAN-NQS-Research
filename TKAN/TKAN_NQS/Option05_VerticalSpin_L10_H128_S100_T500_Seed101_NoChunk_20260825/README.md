# Option-5 causal vertical-spin ablation

This isolated arm tests only the explicit upper-site spin signal used by prior 2D
RNN neural quantum states. The unchanged parent input is supplemented by the
already generated one-hot spin at the same x coordinate in the previous row.

No vertical hidden, cell, or branch state is added. All weights and state widths,
including the five `4 -> 8` SineKAN branches, remain unchanged at 57,828
parameters. The run keeps the periodic L10, H128, 100-sample, 500-step, Adam
`5e-4`, seed-101, learned-complex-phase, no-Marshall, no-symmetry, full-batch,
no-chunk protocol.

The last-10 gate is `-0.5744965286` for the parent and `-0.6533686981` for Moss.
