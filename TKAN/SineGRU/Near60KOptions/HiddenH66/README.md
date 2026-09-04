# HiddenH66

This isolated option changes only the four-direction main hidden width:

```text
H=66, K=5, A=4, D=8, G=8
```

The candidate-hidden, update-hidden, and carried-state matrices use `[264,66]`;
the two branch-to-main projections use `[40,66]`. The complex NQS has `59,832`
trainable parameters and `160` non-trainable sine phases.

The parent `SineGRU` source remains unchanged.
