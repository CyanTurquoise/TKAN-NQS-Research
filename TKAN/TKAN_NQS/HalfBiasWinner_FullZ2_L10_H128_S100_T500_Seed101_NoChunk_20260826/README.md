# Half-bias retained winner: full global-spin-flip Z2 counterpart

This isolated copy-on-write directory leaves every parent source and result
untouched. It preserves the retained 60,475-parameter winner's equations:

- five shallow `4 -> 8`, grid-8 SineKAN branches;
- causal snake traversal with the retained vertical hidden and spin frontiers;
- context-aware branch maps, KAN candidate coupling, and signed KAN cell write;
- row-turn horizontal-spin reset and vertical periodic spin/hidden paths;
- `0.12` probability-head kernel initialization;
- `+0.5` initial main forget-gate bias.

The single intentional change is an internal full-model Z2 constraint for the
fixed-site global spin flip `s -> 1-s`. Adjacent feature coordinates carry the
regular representation. Every branch, recurrent, context, spin, boundary,
aggregation, probability-head, and phase-head map is Reynolds-projected. The
two KAN coupling scalars and five wrap-hidden scales are invariant scalars.

The model has 60,475 raw trainable scalars and 30,241 effective degrees of
freedom at H=128. It remains a normalized autoregressive NQS and targets the
even sector `psi(1-s)=psi(s)`. Spatial reversal is not constrained.

Locked training conditions are periodic L=10 nearest-neighbour Heisenberg,
H=128, 100 samples, 500 Adam updates at `5e-4`, all 100 samples and all 200
bonds in one 20,000-row connected-state scoring call, fixed SineKAN grids, and
no chunking. Marshall, U(1), C4v, spatial parity, and the legacy spin-parity
orbit wrapper are off.

CPU verification only:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  TKAN/TKAN_NQS/HalfBiasWinner_FullZ2_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

The tests do not launch the 500-step experiment. A production run must invoke
`run_experiment.py` explicitly with exactly one visible GPU and a fresh output
directory.
