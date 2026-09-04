# HiddenProjection SineGRU one-seed GPU test

This isolated experiment tests the natural hidden-conditioned branch design
without modifying the parent `SineGRU/model.py`, `SineGRU/nqs.py`, or any
previous result directory.

## Isolated change

Each of the five SineKAN branches receives the concatenated four-neighbour Moss
hidden context through its own learned matrix:

```text
hidden_context : [B,4*64] = [B,256]
W_hidden,k     : [256,4]

branch_input_k = spin_context W_spin,k
               + q_k W_state,k
               + hidden_context W_hidden,k
```

The projection is Glorot-initialized with seed offset 11 and has no bias. It
adds 1,024 trainables per branch and 5,120 total. The complex NQS has 61,660
trainables versus 56,540 in the parent. The branch input remains `A=4`; the
SineKAN bank is not widened to 260 inputs.

## Locked protocol

```text
periodic L=10 square Heisenberg J=1
H=64, K=5, A=4, D=8, G=8
100 samples/update, 500 Adam updates, constant learning rate 5e-4, seed 101
complex phase head, Marshall=False, U1=False, C4v=False, parity=False
no gradient clipping, probability clipping, fallback, or automatic repair
CUDA_VISIBLE_DEVICES=1, NVIDIA GeForce RTX 4090 D
```

All 18 architecture, causality, batch-independence, normalization, interface,
gradient, Hamiltonian, and one-update tests passed before the full run.

## Descriptive result

| Model | Parameters | Final E/site | Last-10 mean E/site | Last-50 mean E/site | Recorded training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parent SineGRU | 56,540 | -0.5000183487 | -0.4997217293 | -0.4994587517 | 157.967 s |
| HiddenProjection | 61,660 | -0.4980904388 | -0.4983506088 | -0.4985728531 | 180.015 s |

For the predeclared last-10 training metric, HiddenProjection minus parent is
`+0.0013711205/site` (higher is worse). Recorded training time is `1.140x` the
parent and mean post-trace step time is `1.145x` the parent.

The unusually low HiddenProjection row at step 315 (`-0.583307/site`) has a
within-step local-energy SD of `0.883032/site` and gradient norm `2157.443`.
It is retained in the raw data and figures but treated as a high-variance
training estimate, not an evaluated minimum.

This is one independent seed with correlated training rows and no independent
post-checkpoint evaluation. It supports only a finite-budget descriptive
ablation, not a significance, robustness, or general performance claim.

## Artifacts

The run directory contains the locked protocol, 500-row `training.csv`, result
summary, TensorFlow checkpoint, combined comparison data, numeric summaries,
analysis report, statistical limitations, figure catalog, and figures in PDF,
SVG, and 600-DPI PNG formats.

The main requested plots are:

- `figure-01-hidden-projection-energy-vs-step`
- `figure-02-hidden-projection-energy-vs-time`
- `figure-03-parent-vs-hidden-projection-energy`
- `figure-04-training-time-comparison`

## Reproduction commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider \
  /path/to/TKAN/TKAN/SineGRU/HiddenProjection/tests \
  tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --lattice-size 10 --samples 100 --steps 500 --learning-rate 0.0005 \
  --seed 101 --print-every 10 \
  --output results/hidden_projection_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260831

MPLCONFIGDIR=/tmp/hidden-projection-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/hidden_projection_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260831
```
