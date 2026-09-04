# SineGRU paper-remedy experiment: AGD versus square modulus

This isolated folder tests two published/preprint remedies for the configuration
collapse observed in the periodic SineGRU NQS. It does not change
`SineGRU/model.py`, `SineGRU/nqs.py`, or the completed baseline experiment.

## Matched protocol

Both new arms keep:

```text
periodic L=10 square Heisenberg J=1
H=64, K=5, A=4, D=8, G=8
56,540 trainable parameters
100 raw samples/update
500 Adam updates
constant learning rate 5e-4
seed 101
use_complex=True
Marshall=False, U1=False, C4v=False, parity=False
no gradient clipping, probability clipping, epsilon, fallback, or NaN repair
```

The existing completed softmax+Adam run is the control.

## Arm 1: AGD

Source: Zhou et al., *Enhanced NQS via Annealed Gradient Descent*,
[arXiv:2607.18865v2](https://arxiv.org/abs/2607.18865).

The 100 raw ancestral samples are compressed to physically distinct
configurations. AGD uses

```text
T(t) = 6 - 5 min(1, t/50)
w = softmax(stop_gradient(log P_unique) / T)
E_base = sum(w E_loc_unique)
L = 2 Re sum(w (E_loc_unique-E_base) conj(log psi_unique))
```

Occurrence counts reconstruct the ordinary 100-sample energy curve but do not
enter the AGD weights. `T0=6` is the paper's 2D `J2/J1=0` value; 50 decay steps
preserve its `30,000/300,000=10%` schedule fraction. This is not a reproduction:
the paper used a different lattice/model/LR schedule and `10^12` nominal draws.

## Arm 2: MOD

Source: Jreissaty et al., *Entanglement and optimization within autoregressive
neural quantum states*, Physical Review Research 8, 013147 (2026),
[arXiv:2509.12365v3](https://arxiv.org/abs/2509.12365).

Only the conditional probability map changes:

```text
p_j = raw_j^2 / sum_i raw_i^2
```

The probability and phase heads, initialization, recurrence, optimizer, and
parameter count remain unchanged. No denominator epsilon is used, and the
authors' downstream `nan_to_num` operation is intentionally not copied.
`raw=[0,0]` therefore remains undefined. The paper reports MOD VMC only as a
preliminary, model-dependent direction, so this is a controlled transplant, not
a reproduction.

## Commands

```sh
PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES= \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant agd --output results/paper_remedies_l10_seed101/agd

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_experiment.py \
  --variant modulus --output results/paper_remedies_l10_seed101/modulus

PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow CUDA_VISIBLE_DEVICES=1 \
/path/to/TKAN/TKAN/Env/TKANQS/bin/python -B diagnose_baseline.py \
  --output results/paper_remedies_l10_seed101/baseline_checkpoint_diagnostics.json

MPLCONFIGDIR=/tmp/sinegru-paper-remedies-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/paper_remedies_l10_seed101
```

Each arm records the full curve, timing, checkpoint, source hashes, and a matched
post-checkpoint mechanism diagnostic. The analyzer compares ordinary energy,
entropy proxy, timing, connected-state amplitude ratios, off-diagonal energy,
and exact Néel concentration. Because there is one seed per arm, all conclusions
are descriptive.
