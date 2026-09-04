# Parameter-matched SineGRUMLP full-Heisenberg diagnostic

This isolated experiment compares the parameter-matched SineGRUMLP replacement
with the native SineKAN SineGRU control. Both diagonal and off-diagonal local
energies enter the VMC gradient:

```text
H_train = H_diag + H_off
```

The replacement changes only the five branch basis layers. Every compatible
recurrent, projection, carried-state, amplitude-head, and phase-head tensor is
copied bitwise from a fresh native SineGRU initialized with seed 101.

## Locked protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` |
| Hidden width | `H=64` |
| Branches | five independent `4 -> 24 -> 8` MLPs |
| MLP activation | hidden `tanh`, linear output |
| Trainable parameters | `56,540` |
| Samples/update | `100` |
| Adam updates | `500` |
| Learning rate | constant `5e-4` |
| Training seed | `101` |
| Fresh evaluation | `2,000` samples, seed `1901` |
| Complex phase | enabled |
| Marshall/U(1)/C4v/parity | disabled |
| Gradient/probability clipping | disabled |
| Chunking | disabled |
| Local-energy batching | all 100 samples and all 200 bonds in one call |

Training records the full objective and its diagonal/off-diagonal components on
every pre-update sample batch. Fresh checkpoint evaluation records energy,
support, connected-amplitude, phase, and conditional-probability diagnostics.

## Completed seed-101 result

| Arm | First E/N < -0.49 | Fresh E/N | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SineKAN control | step 75 | -0.49919936 | -0.49915501 | -0.00004437 | 0.9585 | 0.0100 |
| Matched MLP | step 98 | -0.49908516 | -0.49826002 | -0.00082512 | 0.9165 | 0.0105 |

The MLP delays concentration and spreads mass more evenly across the dominant
configurations, but does not retain broad quantum support. Its largest sampled
configuration has fraction `0.48` versus `0.7565` for SineKAN, while collision
effective support remains only `2.37` versus `1.63` configurations. The fresh
total-energy delta is just `+0.00011420/site`, or `0.60` combined fixed-
checkpoint Monte Carlo SE. This is the same classical failure class, not an
escape.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --output results/sinegru_mlp_full_h_l10_h64_mlp24_s100_t500_lr5e4_seed101_gpu1_20260903

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B evaluate_checkpoint.py \
  --run-dir results/sinegru_mlp_full_h_l10_h64_mlp24_s100_t500_lr5e4_seed101_gpu1_20260903

MPLCONFIGDIR=/tmp/sinegru-mlp-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/sinegru_mlp_full_h_l10_h64_mlp24_s100_t500_lr5e4_seed101_gpu1_20260903 \
  --baseline-run ../../../SineGRU/experiments/MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902/results/sinegru_moss_init_factorial_l10_seed101_gpu1_fullbatch_20260902/native_recurrent_native_heads
```
