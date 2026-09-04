# BranchD12

This isolated option changes only the five SineKAN branch output/state widths:

```text
H=64, K=5, A=4, D=12, G=8
```

Each branch maps `[B,4] -> [B,12]`, the five outputs concatenate to `[B,60]`,
and the candidate/update spin projections have shape `[60,64]`. The complex NQS
has `59,880` trainable parameters and `160` non-trainable sine phases.

The parent `SineGRU` source remains unchanged.
