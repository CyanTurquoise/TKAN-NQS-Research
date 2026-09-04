# SineGRU off-diagonal-only VMC diagnostic

This isolated experiment leaves `SineGRU/model.py`, `SineGRU/nqs.py`, and all
earlier experiment folders unchanged. It tests whether the existing SineGRU can
optimize the exchange/off-diagonal contribution when the diagonal Ising term is
removed from the **training objective only**.

The new training Hamiltonian is

```text
H_train = H_off
```

instead of the physical Heisenberg objective

```text
H_full = H_diag + H_off.
```

This is a mechanism diagnostic, not a Heisenberg ground-state calculation. The
final checkpoint is therefore evaluated independently with the unchanged full
Heisenberg Hamiltonian as well as its diagonal and off-diagonal components.

## Completed seed-101 result

| Arm | Fresh full E/N | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full-H training control | -0.49919936 | -0.49915501 | -0.00004437 | 0.9585 | 0.0100 |
| Off-diagonal-only training | -0.12500903 | -0.10059001 | -0.02441903 | 0.0000 | 1.0000 |

The off-diagonal-only checkpoint has mean connected-ratio magnitude `0.683046`
but connected phase cosine only `-0.058020`. It therefore learns broad connected
amplitude support and a small negative exchange contribution, while remaining
far from the phase alignment needed for a strong negative off-diagonal energy.
This is positive but limited one-seed evidence of off-diagonal detection, not a
competitive full-Heisenberg result.

## Minimum-delta contract

The existing native SineGRU full-Heisenberg run is reused as the control. The
new arm changes only the local energy used in the centered VMC gradient. Model,
initialization, sampler, phase head, optimizer, sample count, update count,
learning rate, symmetry settings, clipping settings, and full-batch evaluation
remain matched.

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` |
| Model | SineGRU `H=64`, `K=5`, `A=4`, `D=8`, `G=8` |
| Trainable parameters | `56,540` |
| Samples/update | `100` |
| Adam updates | `500` |
| Learning rate | constant `5e-4` |
| Training seed | `101` |
| Fresh evaluation | `2,000` samples, seed `1901` |
| Complex phase | enabled |
| Marshall/U(1)/C4v/parity | disabled |
| Gradient/probability clipping | disabled |
| Local-energy batching | all samples and all 200 bonds in one call |

Each training row records the off-diagonal objective, the diagonal contribution
on the same samples, their full-Heisenberg sum, the VMC loss, mean log
probability, gradient norm, and timing.

## Interpretation rule

Evidence that SineGRU can discover the off-diagonal term requires the fresh
checkpoint to show all of the following relative to the matched full-H control:

1. a more negative real off-diagonal energy;
2. larger connected-amplitude ratios;
3. connected phase cosine moving toward `-1`;
4. enough probability support that the result is not a single-mode artifact.

A lower off-diagonal training objective alone is insufficient. Full energy and
support are always reported, and the 2,000 evaluation samples quantify Monte
Carlo uncertainty for one fixed checkpoint rather than training-seed
uncertainty.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --output results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B evaluate_checkpoint.py \
  --run-dir results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903

MPLCONFIGDIR=/tmp/sinegru-offdiag-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903 \
  --baseline-run ../MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902/results/sinegru_moss_init_factorial_l10_seed101_gpu1_fullbatch_20260902/native_recurrent_native_heads
```
