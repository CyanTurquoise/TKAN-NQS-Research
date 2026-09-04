# SineGRUMLP

`SineGRUMLP` is a copy-on-write SineGRU variant in which each of the five
SineKAN `[B,4] -> [B,8]` transforms is replaced by an independent traditional
MLP:

```text
Dense(4 -> 24, tanh, no bias) -> Dense(24 -> 8, linear, bias)
```

Each MLP has exactly 296 trainable parameters, matching one original SineKAN
branch. The complete complex NQS therefore remains at 56,540 trainables.

The original SineGRU branch projections, five carried `q` states, branch-state
update, `[B,40]` concatenation, candidate path, update gate, carried hidden
path, spatial routing, probability/phase heads, autoregressive sampling, and
wavefunction scoring are unchanged. Shared initialization tensors are copied
bitwise from a fresh native SineGRU instance; MLP weights use explicit seeded
LeCun-normal initialization. No output rescaling is applied.

The original `SineGRU/` folder is not modified.

## Completed L10 seed-101 diagnostic

Under the matched 500-update full-Heisenberg protocol, the MLP replacement
reached fresh `E/N=-0.49908516`, with `91.65%` exact-Neel samples and
`E_off/N=-0.00082512`. It delayed but did not prevent the same classical
support-collapse failure seen in the SineKAN control.

See
`experiments/FullHeisenberg_L10_H64_MLP24_S100_T500_LR5e4_Seed101_GPU_20260903/`.
