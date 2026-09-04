# SineGRU factor-isolation sequence

This isolated package decomposes the parent SineGRU spin path into three nested
experimental arms. The existing parent supplies the fourth arm.

| Arm | Candidate spin path | Update spin path | Global branch q |
| --- | --- | --- | --- |
| `affine_no_q` | direct `[B,8] -> [B,64]` affine | direct affine | no |
| `candidate_kan_no_q` | five SineKAN branches `[B,40] -> [B,64]` | direct affine | no |
| `candidate_kan_q` | five recurrent SineKAN branches | direct affine | yes |
| saved parent | five recurrent SineKAN branches | same `[B,40]` KAN context | yes |

Every arm preserves the four-direction hidden candidate/update/carry paths,
periodic neighbor routing, snake causality, probability head, complex phase
head, sampler, scorer, Hamiltonian, and VMC estimator. The sequence therefore
adds candidate nonlinearity, then global q recurrence, then KAN control of the
update gate.

This is a mechanism sequence, not a parameter-matched capacity comparison.
Every result must report its exact parameter count. No clipping, fallback,
automatic repair, normalization, or recovery path is added.
