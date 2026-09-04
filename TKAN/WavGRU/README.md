# WavGRU

This isolated derivative preserves the periodic four-direction SineGRU/Moss
recurrence and replaces only its five feed-forward SineKAN transforms with
parameter-matched Morlet Wav-KAN transforms. The original `SineGRU` directory
is unchanged.

## Locked structure

- main hidden width: `H=64`
- branches: `K=5`
- branch input width: `A=4`
- branch output/state width: `D=8`
- Morlet wavelets per input-output edge: `M=3`
- fixed Morlet carrier: `omega0=5`
- local spin dimension: `2`
- trainable parameters with complex phase head: `56,540`

Each branch maps `[B,4] -> [B,8]` as

```text
u[b,o,i,m] = (x[b,i] - translation[o,i,m]) / scale[o,i,m]
psi[u] = cos(5u) exp(-u^2/2)
y[b,o] = sum_{i,m} weight[o,i,m] psi[u] + bias[o]
```

The three trainable tensors `wavelet_weight`, `translation`, and `log_scale`
have shape `[8,4,3]`; the output bias has shape `[8]`. This gives exactly 296
trainables per branch, matching the replaced SineKAN branch, and 1,480 across
five branches.

This is a parameter-matched Wav-KAN derivative, not the official single-wavelet
layer. It uses the official real Morlet formula. The only stability-specific
change is `scale = exp(log_scale) + epsilon`, which keeps the denominator
positive and nonzero. It deliberately adds no clipping, fallback, automatic
repair, dropout, or recovery path. The official BatchNorm is omitted because
batch-dependent scoring violates the NQS sample-independence contract.

Everything outside the five feed-forward basis transforms is retained:

- spin and branch-state projections;
- five recurrent branch states and their elementwise update;
- `[B,40]` branch aggregation;
- candidate, update, hidden, and carried-state paths;
- periodic neighbor routing and snake causality;
- probability and complex phase heads;
- sampling, scoring, optional U(1), C4v, and parity interfaces.

No result from SineGRU, Moss, or official Wav-KAN is inherited by this untrained
architecture.
