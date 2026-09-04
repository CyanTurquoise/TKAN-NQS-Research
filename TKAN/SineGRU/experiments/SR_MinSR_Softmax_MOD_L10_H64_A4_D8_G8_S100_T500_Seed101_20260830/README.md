# SR and MinSR replacement test for SineGRU

This isolated experiment leaves every neural model unchanged. It compares
matrix-free stochastic reconfiguration (SR) and sample-space MinSR on the
existing softmax and square-modulus SineGRU NQS models.

## Locked protocol

```text
periodic 10 x 10 square Heisenberg J=1
H=64, K=5, A=4, D=8, G=8
56,540 trainable parameters
100 samples/update
500 updates
base natural-gradient step size 5e-4
constant Tikhonov damping lambda=0.1
no momentum
seed 101
use_complex=True
Marshall=False, U1=False, C4v=False, parity=False
no clipping, fallback, epsilon, or NaN repair
float64 SR/MinSR solve arithmetic
```

For real parameters and complex log amplitudes, the centered log-derivative
matrix is represented as a real `2Ns x P` matrix `A`. Both optimizers solve

```text
(A^T A + lambda I) direction = A^T target
```

SR uses matrix-free conjugate gradient in parameter space. MinSR uses the exact
push-through identity

```text
direction = A^T (A A^T + lambda I)^-1 target
```

with a `2Ns x 2Ns = 200 x 200` dense solve. With the same damping and an exact
solve, the two directions are mathematically identical. The comparison mainly
tests solver accuracy and compute cost. The learning rate is intentionally kept
at the Adam value, so this is not an optimizer-tuned reproduction.

The damping choice is informed by Attar, Aboussalah, and Hibat-Allah,
*Quantum Geometric Tensor Preconditioning for Stable Training of Recurrent
Neural Quantum States*, [arXiv:2608.18065](https://arxiv.org/abs/2608.18065),
which reports strong damping sensitivity in two-dimensional RNN NQS models.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=0 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant softmax_sr --output results/sr_minsr_softmax_mod_seed101/softmax_sr

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant softmax_minsr --output results/sr_minsr_softmax_mod_seed101/softmax_minsr

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=0 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant modulus_sr --output results/sr_minsr_softmax_mod_seed101/modulus_sr

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant modulus_minsr --output results/sr_minsr_softmax_mod_seed101/modulus_minsr

MPLCONFIGDIR=/tmp/sinegru-sr-minsr-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/sr_minsr_softmax_mod_seed101
```

The analysis also includes the already completed matched Adam controls. Every
new arm saves a checkpoint, complete curve CSV, protocol/result JSON, timing,
solver diagnostics, and post-checkpoint connected-state diagnostics.
