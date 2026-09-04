# ResidualAdded SineGRU L10 one-seed GPU diagnostic

This isolated experiment tests `SineGRU/ResidualAdded` while leaving the parent
`SineGRU/model.py` and `SineGRU/nqs.py` unchanged. The only architectural
difference is two zero-initialized `[8,64]` affine spin residual matrices.

## Locked full-run protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` |
| Hidden width | `H=64` |
| SineKAN branches | `K=5`, `A=4`, `D=8`, `G=8` |
| Trainable parameters | `57,564` (`+1,024`) |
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

The energy stored in row `k` is sampled before update `k`. The final checkpoint
is therefore one optimizer update newer than the final plotted energy, and no
independent post-checkpoint evaluation is performed.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --lattice-size 10 --samples 100 --steps 500 --learning-rate 0.0005 \
  --seed 101 --print-every 10 \
  --output results/residual_added_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829

MPLCONFIGDIR=/tmp/residual-added-l10-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/residual_added_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829
```

The runner records `protocol.json`, `training.csv`, `result.json`, a checkpoint,
GPU metadata, and synchronized per-step timing. The analyzer creates PDF, SVG,
and 600-DPI PNG energy/timing figures plus a strict one-seed analysis bundle.
The plotting-only command uses `MossTF217` because `TKANQS` does not contain
Matplotlib; training and checkpoint creation remain in the CUDA-enabled
`TKANQS` environment.
