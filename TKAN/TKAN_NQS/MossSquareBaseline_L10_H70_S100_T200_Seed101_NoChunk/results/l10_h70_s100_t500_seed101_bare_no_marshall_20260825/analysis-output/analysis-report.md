# Moss Square bare no-Marshall diagnostic

The unchanged Moss periodic model was run with chunking disabled under the
locked L=10, H=70, seed=101,
100-sample, 500-step protocol.

| Metric | Value |
| --- | ---: |
| First sampled energy/site | 0.4764698410 |
| Final sampled energy/site | -0.6532379913 |
| Best sampled energy/site | -0.6597078705 (step 472) |
| Last-10 mean energy/site | -0.6533686981 |
| Training time | 43.567 s (0 min 43.6 s) |
| Trainable parameters | 60,344 |

This is one seed and a finite training budget. The final plotted energy is
sampled before update 500; the saved checkpoint is after update
500 and was not independently evaluated.
