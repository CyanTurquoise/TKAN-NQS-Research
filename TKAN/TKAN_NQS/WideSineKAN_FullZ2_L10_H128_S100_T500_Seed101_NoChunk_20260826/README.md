# Wide SineKAN TKAN-NQS: full global-spin-flip Z2 counterpart

This isolated copy-on-write directory leaves the option-5 parent and its stored
result untouched. It retains the exact wide architecture:

- H=128;
- five independent shallow SineKAN branches;
- branch dimensions `4 -> 8` and sine grid size 8;
- unchanged TKAN input/forget/candidate equations and branch-state update;
- corrected `stack -> transpose -> reshape` aggregation;
- unchanged one-dimensional snake scan and dense probability/phase interfaces;
- original +1.0 forget-gate bias and ordinary probability-head initialization.

The sole model intervention is internal full-model Z2 enforcement for the
fixed-site global spin flip `s -> 1-s`. All branch, recurrent, aggregation, and
head maps are Reynolds-projected. Frequency and nontrainable phase rows are
pair-tied. The model retains 57,828 raw trainable scalars and has 28,914
analytically effective degrees of freedom.

The locked run is periodic L=10 nearest-neighbour Heisenberg, 100 samples, 500
Adam updates at `5e-4`, one all-sample/all-200-bond local-energy call over
20,000 connected configurations, fixed SineKAN structure, and no chunking.
Marshall, U(1), C4v, spatial parity, and the legacy spin-parity orbit wrapper
are off.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  TKAN/TKAN_NQS/WideSineKAN_FullZ2_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

The tests do not launch training. `run_experiment.py` requires an explicit
fresh output directory and exactly one visible GPU when invoked separately.
