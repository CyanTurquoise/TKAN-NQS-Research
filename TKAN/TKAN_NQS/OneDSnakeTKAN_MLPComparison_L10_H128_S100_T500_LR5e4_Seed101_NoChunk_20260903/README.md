# One-branch TKAN_NQS: native KAN versus matched MLP

This copy-on-write experiment leaves `TKAN_NQS/OneDSnakeTKAN`, the original
TKAN source, and all prior results unchanged. It compares:

| Arm | Branch | Branch trainables | Total trainables |
| --- | --- | ---: | ---: |
| `native_kan` | original `KANLinear(2 -> 2)` | 34 | 51,250 |
| `matched_mlp` | `Dense(2 -> 8, tanh, no bias) -> Dense(8 -> 2)` | 34 | 51,250 |

Only the nonlinear branch is changed. The packed TKAN input/forget/candidate
paths, `h/c/q` state routing, branch-state recurrence, output-gate aggregation,
snake autoregression, probability head, phase head, Hamiltonian, and VMC loss
remain unchanged. All 12 shared tensor groups are copied bitwise from the
native-KAN initialization.

Both arms deliberately use the same no-floor probability map so no probability
clipping distinguishes them. No gradient clipping, chunking, fallback, retry,
repair, or automatic numerical substitution is present.

## Locked production protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` |
| Hidden width | `H=128` |
| Branch state/input/output | `q:[B,2]`, `[B,2] -> [B,2]` |
| Samples/update | `100` |
| Adam updates | `500` |
| Learning rate | constant `5e-4` |
| Training seed | `101` |
| Hamiltonian reward | full `E_diag + E_off` |
| Fresh evaluation | `2,000` samples, seed `1901` |
| Marshall/U(1)/C4v/parity | disabled |
| Gradient/probability clipping | disabled |
| Chunking | disabled |
| Local energy | all 100 samples x all 200 bonds in one call |

The initial fixed-input branch RMS is recorded rather than tuned: MLP `0.9102`,
KAN `0.7090`.

## Completed seed-101 result

| Arm | First E/N < 0 | First E/N < -0.5 | Fresh E/N | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native KAN | step 118 | step 456 | -0.54814136 | -0.39320502 | -0.15493634 | 0.0170 | 0.9625 |
| Matched MLP | step 203 | not reached | -0.11830781 | -0.06752001 | -0.05078781 | 0.0000 | 1.0000 |

Both checkpoints retain broad support; neither failure is a Neel-support
collapse. Native KAN undergoes a late quantum descent after roughly step 390,
while the MLP continues a slower improvement and has its best training row at
step 496. Under this fixed 500-update budget, KAN learns substantially stronger
antiferromagnetic diagonal correlations and more coherent connected phases.

The MLP is faster per update (`0.178` versus `0.275` median seconds after
tracing), but its fresh energy is `0.429834/site` higher. This is one-seed
finite-budget evidence, not proof that the MLP is less expressive or cannot
catch up with a longer schedule.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --arm native_kan --output results/kan_vs_mlp_l10_seed101_20260903_v2/native_kan

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --arm matched_mlp --output results/kan_vs_mlp_l10_seed101_20260903_v2/matched_mlp

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B evaluate_checkpoint.py \
  --arm native_kan --run-dir results/kan_vs_mlp_l10_seed101_20260903_v2/native_kan

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B evaluate_checkpoint.py \
  --arm matched_mlp --run-dir results/kan_vs_mlp_l10_seed101_20260903_v2/matched_mlp

MPLCONFIGDIR=/tmp/tkan-mlp-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/kan_vs_mlp_l10_seed101_20260903_v2
```
