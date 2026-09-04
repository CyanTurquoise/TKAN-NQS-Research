# Exact square-modulus output comparison

This isolated experiment tests the square-modulus conditional probability map

\[
p_j = \frac{r_j^2}{\sum_k r_k^2}
\]

on three frozen autoregressive NQS parents:

1. original periodic Moss `MDPeriodic`, `H=70`;
2. unmodified TKAN Option 5, `H=128`;
3. the best bare TKAN from `codex://threads/01a038e0-ac60-74f1-a090-01cd540abeb5`,
   with the accumulated spatial paths, probability-head initialization scale
   `0.12`, and initial forget bias `0.5`.

The parent source trees and their completed softmax result folders are not
modified. Each MOD arm keeps the corresponding parent architecture,
initialization, phase path, Hamiltonian, optimizer, learning rate, sample count,
step count, seed, gradient clipping, and no-symmetry/no-Marshall settings.

The MOD implementation is exact: it contains no denominator epsilon,
probability floor, clamping, NaN repair, MOD/softmax mixture, retry, or fallback.
Consequently, simultaneous zero raw outputs are allowed to produce undefined
probabilities and fail the run; that is part of the formulation being tested.

## Locked protocol

| Field | Moss | Option 5 | Best bare TKAN |
|---|---:|---:|---:|
| Lattice | periodic 10 x 10 | periodic 10 x 10 | periodic 10 x 10 |
| Hidden width | 70 | 128 | 128 |
| Samples/update | 100 | 100 | 100 |
| Updates | 500 | 500 | 500 |
| Adam learning rate | 5e-4 | 5e-4 | 5e-4 |
| Seed | 101 | 101 | 101 |
| Local-energy batching | all samples/bonds | all samples/bonds | all samples/bonds |

The primary descriptive endpoint is the mean energy per site over the final 10
training rows. With one seed per arm and no independent final evaluation, the
results are screening evidence rather than an inferential performance claim.

## Commands

Run contracts:

```sh
../../Env/TKANQS/bin/python -B -m pytest -p no:cacheprovider tests/test_tkan_modulus.py -q
../../Env/MossTF217/bin/python -B -m pytest -p no:cacheprovider tests/test_moss_modulus.py -q
```

Run the MOD arms:

```sh
CUDA_VISIBLE_DEVICES=0 ../../Env/TKANQS/bin/python -B run_tkan_arm.py --arm option5_mod --output results/option5_mod
CUDA_VISIBLE_DEVICES=1 ../../Env/MossTF217/bin/python -B run_moss_arm.py --output results/moss_h70_mod
CUDA_VISIBLE_DEVICES=0 ../../Env/TKANQS/bin/python -B run_tkan_arm.py --arm best_bare_mod --output results/best_bare_mod
```

Validate and plot:

```sh
MPLCONFIGDIR=/tmp/mod-mpl-python3 python3 -B analyze_results.py
```
