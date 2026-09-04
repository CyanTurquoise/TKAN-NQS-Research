# Near-60K SineGRU options

This folder isolates two parameter-matched widening choices without modifying
the parent SineGRU:

| Variant | H | D | Complex parameters |
| --- | ---: | ---: | ---: |
| BranchD12 | 64 | 12 | 59,880 |
| HiddenH66 | 66 | 8 | 59,832 |

All other architecture settings remain `K=5`, `A=4`, and `G=8`. The shared
experiment under `experiments/` uses the former periodic L10, 100-sample,
500-step, Adam `5e-4`, seed-101 unconstrained-complex protocol.
