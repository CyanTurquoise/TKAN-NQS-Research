# Moss-carry TKAN mechanism sequence

This copy-on-write experiment runs four independently initialized arms of the
same H64 model. Every arm copies the complete fresh, untrained Moss H64
candidate, update, `Wmerge`, probability head, and phase head. The TKAN-memory
and KAN-output subsystems are also bitwise paired across arms and enter through
zero-initialized trainable scalar gains.

| Arm | TKAN-memory mask | KAN-output mask |
|---|---:|---:|
| `exact_moss` | 0 | 0 |
| `tkan_memory_only` | 1 | 0 |
| `kan_output_only` | 0 | 1 |
| `full_hybrid` | 1 | 1 |

The four spatial hidden states use Moss routing. A single TKAN cell state and
five KAN branch states are carried globally in snake order. KAN is excluded
from cell-memory writing, but it still affects later recurrence through the
stored output hidden state when its output gain becomes nonzero.

Locked production conditions are periodic L10, H64, K5/A4/D8/G8, 100 samples,
500 Adam updates, learning rate 5e-4, seed 101, complex wavefunction, and no
Marshall/U(1)/C4v/parity, gradient clipping, probability clipping, chunking,
fallback, repair, or retry. Every training update evaluates all 100 samples and
200 bonds in one call. Fresh checkpoint evaluation uses 2,000 samples and 200
bonds in one call.

The `exact_moss` arm is the Moss equation and untrained Moss initialization
inside this unclipped Keras-3 harness. It is not the historical clipped Moss
training protocol or its runtime.
