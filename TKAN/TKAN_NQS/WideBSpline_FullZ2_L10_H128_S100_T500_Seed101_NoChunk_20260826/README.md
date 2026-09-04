# Wide B-spline TKAN-NQS: full global-spin-flip Z2 counterpart

This isolated copy-on-write directory leaves the wide option-2 parent and its
stored result untouched. It retains:

- H=128 and five independent `4 -> 8` KANLinear branches;
- grid size 3 and branch spline orders 0, 1, 2, 3, and 4;
- LayerNorm, ReLU base path, Cox--de Boor spline path, and their additive output;
- the original +1.0 forget bias and ordinary probability/phase initialization;
- the corrected multi-branch aggregation and unchanged simple snake scan.

The sole model intervention is full internal Z2 enforcement for the fixed-site
global spin flip `s -> 1-s`. LayerNorm affine parameters and grid rows are
pair-tied; base and basis-slot spline maps are projected; every recurrent,
branch-state, aggregation, probability-head, and phase-head map is projected.

The model retains 57,388 raw trainable scalars and has 28,694 analytically
effective degrees of freedom. It remains a normalized autoregressive NQS and
targets `psi(1-s)=psi(s)`. Spatial reversal is not constrained.

The locked run is periodic L=10 nearest-neighbour Heisenberg, 100 samples, 500
Adam updates at `5e-4`, one all-sample/all-200-bond local-energy call over
20,000 connected configurations, fixed grids, and no chunking. Marshall, U(1),
C4v, spatial parity, and the legacy spin-parity orbit wrapper are off.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  TKAN/TKAN_NQS/WideBSpline_FullZ2_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

The tests do not launch training. `run_experiment.py` requires an explicit
fresh output directory and exactly one visible GPU when invoked separately.
