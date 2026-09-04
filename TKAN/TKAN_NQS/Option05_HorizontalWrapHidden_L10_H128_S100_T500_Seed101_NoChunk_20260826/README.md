# Option-5 horizontal periodic-wrap hidden ablation

This copy-on-write arm starts from the current best bare TKAN exactly: five
context-aware SineKAN branches, KAN candidate coupling, signed KAN cell write,
directional upper-spin branch inputs, row-turn spin reset, causal vertical-wrap
spin and hidden paths, and a `0.12`-scaled probability-head kernel
initialization.

The only added model factor is a causal horizontal periodic hidden shortcut at
the closing site of each serpentine row. The hidden computed at the row's first
visited site is cached and sent through the existing branch hidden-context map,
multiplied by one new zero-initialized scalar per branch. The five new scalars
raise the parameter count from 60,475 to 60,480. Their zero initialization makes
the initial wavefunction exactly the parent wavefunction.

The locked production protocol remains the periodic 10 x 10 nearest-neighbour
Heisenberg model, H=128, seed 101, 100 samples per update, 500 Adam calls,
constant learning rate `5e-4`, learned complex phase, full 100-sample x 200-bond
local energy, and no chunking, Marshall sign, U(1), C4v, spin-parity, or global
spin-flip constraint.

The focused tests are CPU-safe. They verify exact parent initialization,
parameter arithmetic, boundary activation, autoregressive normalization,
batch independence, a finite full-batch update, and 20,000-entry scoring. The
500-step GPU run is intentionally not launched by this package creation task.
