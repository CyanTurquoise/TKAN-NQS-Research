# Moss reset-by-initialization factorial

This isolated experiment tests two factors in one unified H70 direct-directional
cell while preserving the periodic Moss sampler, scorer, heads, Hamiltonian,
VMC estimator, Adam optimizer, probability floor, and gradient clipping.

| Arm | Reset alpha | Candidate/update initialization |
| --- | ---: | --- |
| `reset_off_tied` | 0 | exact Moss-tied values |
| `reset_off_independent` | 0 | independent update draw |
| `reset_on_tied` | 1 | exact Moss-tied values |
| `reset_on_independent` | 1 | independent update draw |

All four arms allocate 80,574 trainables. In reset-off arms, the reset block
remains in the graph with zero-tensor gradients, giving 60,344 active-forward
parameters and avoiding `None` gradients in the unchanged clipping loop.

The seed-101 initialization snapshot is extracted from a fresh unmodified Moss
H70 model. It preserves the candidate, update, carried-state, amplitude-head,
and phase-head arrays exactly. Candidate and update tensors are bitwise equal in
the Moss initialization, but remain separate variables during training.

Locked production conditions: periodic L10, H70, 100 samples/update, 500 Adam
updates, learning rate 5e-4, seed 101, complex wavefunction, no Marshall/U(1)/
C4v/parity/annealing, probability floor 1e-10, and elementwise gradient clipping
to [-10,10]. Each arm runs in a fresh process on the same visible GPU.

The result is one-seed descriptive evidence, as explicitly requested; it is not
a seed-robust causal estimate.

## Completed result

| Arm | Last-10 train E/N | Fresh 2,000-sample E/N | Exact Neel fraction |
| --- | ---: | ---: | ---: |
| Reset off, tied | -0.65273112 | -0.65467250 | 0.000 |
| Reset off, independent | -0.65395227 | -0.65483427 | 0.000 |
| Reset on, tied | -0.49207298 | -0.49183726 | 0.614 |
| Reset on, independent | -0.65443149 | -0.65346473 | 0.000 |

Only reset-on plus Moss-tied initialization collapses. Its off-diagonal energy
is -0.00215/site and only 4.15% of fresh samples are unique. The other three
arms retain about -0.504 to -0.506/site off-diagonal energy and 100% unique
fresh samples. This identifies a strong reset-by-initialization interaction in
seed 101, not a harmful reset or independent initialization main effect.
