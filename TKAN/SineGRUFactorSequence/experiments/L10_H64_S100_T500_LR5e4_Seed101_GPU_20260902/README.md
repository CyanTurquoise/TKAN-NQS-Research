# SineGRU nested factor-sequence L10 GPU diagnostic

This experiment runs four nested recurrent-core arms under the former SineGRU
protocol. Each arm starts in an independent Python process with seed 101.

| Arm | Candidate spin path | Update spin path | Global q | Parameters |
| --- | --- | --- | --- | ---: |
| `affine_no_q` | direct affine | direct affine | no | 50,564 |
| `candidate_kan_no_q` | five stateless SineKAN branches | direct affine | no | 54,252 |
| `candidate_kan_q` | five recurrent SineKAN branches | direct affine | yes | 54,492 |
| `full_sinegru_q` | five recurrent SineKAN branches | same KAN context | yes | 56,540 |

The first arm is Moss-shaped under the SineGRU harness, not a reproduction of
the historical Moss H70 run: it retains H64, the split SineGRU initializers,
Keras 3, and no clipping.

Every arm uses periodic L10, 100 samples/update, 500 Adam updates, constant
learning rate 5e-4, complex phase, 200 bonds, and no Marshall/U(1)/C4v/parity,
gradient clipping, or probability clipping. The physics and VMC files are
byte-identical to the former SineGRU experiment.

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_all.py \
  --output-root results/sinegru_factor_sequence_l10_seed101_gpu1_20260902
```

Each arm records a checkpoint, protocol/source hashes, complete training CSV,
result JSON, and synchronized time fields. Energy rows are sampled before their
updates; no independent post-checkpoint evaluation is included in the locked
historical protocol.
