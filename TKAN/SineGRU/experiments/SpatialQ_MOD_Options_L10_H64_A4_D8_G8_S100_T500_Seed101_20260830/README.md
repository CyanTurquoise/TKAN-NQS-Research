# Square-modulus SineGRU spatial-q options

This isolated experiment tests three ways of replacing the square-modulus
control's single global snake `q` path with spatially stored branch states. It
does not modify the original SineGRU, NQS wrapper, paper-remedy experiment, or
completed results.

## Arms

| Arm | Routing | Parameters |
| --- | --- | ---: |
| `avg4` | fixed mean of horizontal, upper, horizontal-wrap, vertical-wrap q slots | 56,540 |
| `two_dir` | separate horizontal and upper q projections/carries | 56,740 |
| `four_dir` | four separate Moss-aligned q projections/carries | 57,140 |

Every `q_new:[B,5,8]` is stored at `(x,y)`. Future/unwritten directional slots
remain zero, exactly as in the causal Moss hidden path. The branch outputs
`z:[B,5,8]`, not the updated q states, continue to form the `[B,40]` candidate
and update spin contributions.

## Locked protocol

```text
periodic L=10 square Heisenberg J=1
H=64, K=5, A=4, D=8, G=8
100 samples/update, 500 Adam updates, constant 5e-4, seed 101
square modulus probability output and learned complex phase
Marshall=False, U1=False, C4v=False, parity=False
no gradient clipping, probability clipping, denominator epsilon,
NaN repair, fallback, or automatic device switching
```

The existing global-q square-modulus run is the unchanged control.
The three requested arms use explicit CPU execution because both GPUs were
occupied and the user authorized CPU use. Their timings are comparable with one
another, not with the prior GPU control.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant avg4 --device cpu --output results/spatial_q_mod_l10_seed101_cpu/avg4

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant two_dir --device cpu --output results/spatial_q_mod_l10_seed101_cpu/two_dir

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant four_dir --device cpu --output results/spatial_q_mod_l10_seed101_cpu/four_dir

MPLCONFIGDIR=/tmp/spatial-q-mod-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/spatial_q_mod_l10_seed101_cpu
```

Each arm records 500-row training data, synchronized timing, a checkpoint,
source hashes, and matched seed-1901 mechanism diagnostics. Conclusions are
descriptive because there is one independent seed per arm.
