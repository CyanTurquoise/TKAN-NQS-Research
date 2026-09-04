# Option-5 scaled vertical-hidden ablation

This arm follows the positive fixed vertical-hidden result and isolates one
remaining difference from multidimensional RNNs: direction-specific strength.
Only a trainable 128-element scale is added to the existing vertical hidden path,
initialized to one. Parameter count is 57,956, still below bare Moss's 60,344.

The L10/H128/S100/T500/Adam-5e-4/seed101/full-batch/no-Marshall/no-symmetry/no-chunk
protocol is unchanged. Stage 1 requires last-10 energy below `-0.6533686981`.
