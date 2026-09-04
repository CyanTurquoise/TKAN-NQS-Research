# Moss Square former-protocol diagnostic

The unchanged Moss periodic model was run with chunking disabled under the
locked L=10, H=64, seed=101,
100-sample, 200-step protocol.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | 0.4693227005 |
| Final sampled energy/site | -0.4683818817 |
| Best sampled energy/site | -0.4702302551 (step 197) |
| Last-10 mean energy/site | -0.4672975082 |
| Training time | 27.682 s (0 min 27.7 s) |
| Trainable parameters | 50,564 |

This is one seed and a finite training budget. The final plotted energy is
sampled before update 200; the saved checkpoint is after update 200 and was not
independently evaluated.
