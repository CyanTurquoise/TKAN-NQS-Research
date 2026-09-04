# Moss Square former-protocol diagnostic

The unchanged Moss periodic model was run with chunking disabled under the
locked L=10, H=70, seed=101,
100-sample, 200-step protocol.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | 0.4764698410 |
| Final sampled energy/site | -0.5782047272 |
| Best sampled energy/site | -0.5795715332 (step 198) |
| Last-10 mean energy/site | -0.5743415260 |
| Training time | 28.858 s (0 min 28.9 s) |
| Trainable parameters | 60,344 |

This is one seed and a finite training budget. The final plotted energy is
sampled before update 200; the saved checkpoint is after update 200 and was not
independently evaluated.
