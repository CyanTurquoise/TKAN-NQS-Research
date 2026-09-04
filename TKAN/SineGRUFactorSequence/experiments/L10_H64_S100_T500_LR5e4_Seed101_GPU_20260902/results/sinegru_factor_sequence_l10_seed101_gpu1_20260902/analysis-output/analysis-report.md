# SineGRU nested factor-sequence result

All four fresh seed-101 runs use the same periodic L10 Hamiltonian, 100 samples,
500 Adam updates, learning rate 5e-4, complex phase, and no symmetry, clipping,
or independent post-checkpoint evaluation. Source hashes, protocols, complete
rows, finite values, monotonic timing, and checkpoints passed validation.

| Arm | Parameters | Final E/N | Best row E/N | Last-10 E/N | Last-50 E/N | Last-10 entropy proxy | Training s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Affine, no q | 50,564 | -0.49506241 | -0.49580654 | -0.49310714 | -0.49261097 | 2.0957 | 46.08 |
| Candidate KAN, no q | 54,252 | -0.49953037 | -0.51869545 | -0.49933368 | -0.49926705 | 1.0351 | 117.92 |
| Candidate KAN + q | 54,492 | -0.49987202 | -0.50575756 | -0.49958960 | -0.49961157 | 0.5629 | 160.90 |
| Full SineGRU | 56,540 | -0.49994263 | -0.51331997 | -0.49978290 | -0.49965517 | 0.5260 | 160.77 |

## Adjacent transitions

- `add_candidate_SineKAN`: last-10 delta -0.00622654/site, parameter delta +3,688, time ratio 2.559x.
- `add_global_q_recurrence`: last-10 delta -0.00025592/site, parameter delta +240, time ratio 1.365x.
- `route_SineKAN_context_to_update_gate`: last-10 delta -0.00019330/site, parameter delta +2,048, time ratio 0.999x.

None of the four tail trajectories escaped the classical Neel basin. Adding
candidate SineKAN sharply accelerated convergence toward E/N=-0.5; global q and
KAN update routing made smaller tail changes. These are one-seed, capacity-
changing functional-block results rather than isolated parameter-count effects
or inferential architecture rankings.
