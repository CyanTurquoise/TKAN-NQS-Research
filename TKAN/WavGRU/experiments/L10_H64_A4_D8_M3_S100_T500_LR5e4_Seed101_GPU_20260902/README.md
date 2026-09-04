# Periodic Morlet WavGRU L10 one-seed GPU diagnostic

This isolated experiment leaves the parent `SineGRU` sources unchanged. It
tests the complex periodic WavGRU NQS on the nearest-neighbour antiferromagnetic
Heisenberg model with `J=1`.

## Locked full-run protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` |
| Hidden width | `H=64` |
| Wav-KAN branches | `K=5`, `A=4`, `D=8`, `M=3` |
| Mother wavelet | real Morlet, `omega0=5` |
| Trainable parameters | `56,540` |
| Samples/update | `100` |
| Adam updates | `500` |
| Learning rate | constant `5e-4` |
| Seed | `101` |
| Complex phase head | enabled |
| Marshall sign | disabled |
| U(1) mask | disabled |
| C4v/parity | disabled |
| Gradient/probability clipping | disabled |
| Local energy | all 100 samples x 200 bonds per update |

The branch replacement is parameter matched: each `[B,4] -> [B,8]` branch has
three amplitude, translation, and log-scale parameters per edge plus an output
bias, for 296 trainables per branch. BatchNorm is omitted to preserve NQS batch
independence. The sole numerical-stability addition is positive nonzero scale
via `exp(log_scale) + epsilon`; there are no fallbacks, automatic repairs, or
clipping paths.

The energy stored in row `k` is sampled before update `k`. The final checkpoint
is therefore one optimizer update newer than the final plotted energy. No
independent post-checkpoint evaluation is part of this matched historical
protocol.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --lattice-size 10 --samples 100 --steps 500 --learning-rate 0.0005 \
  --seed 101 --print-every 10 \
  --output results/wavgru_l10_h64_a4_d8_m3_s100_t500_lr5e4_seed101_gpu1_20260902

MPLCONFIGDIR=/tmp/wavgru-l10-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/wavgru_l10_h64_a4_d8_m3_s100_t500_lr5e4_seed101_gpu1_20260902
```

The runner records `protocol.json`, `training.csv`, `result.json`, a checkpoint,
GPU metadata, source hashes, and synchronized per-step timing. The Python-only
analyzer records energy per site versus both optimizer step and cumulative
training time, plus step-time and matched-parent comparison figures.
