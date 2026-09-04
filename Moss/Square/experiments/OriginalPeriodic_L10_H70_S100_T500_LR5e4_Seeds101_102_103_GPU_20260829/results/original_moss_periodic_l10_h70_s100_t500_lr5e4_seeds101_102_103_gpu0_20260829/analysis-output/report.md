# Original Moss periodic H=70 three-seed diagnostic

The byte-identical original `Moss/Square` periodic MDPeriodic model was run at
`H=70` with a complex phase head and 60,344 trainable parameters.
Each seed used 100 samples for 500 Adam updates at constant learning rate 5e-4.
Marshall sign, U(1), C4v, and spin parity were all disabled.

| Seed | Final E/N | Best E/N (step) | Last-10 mean E/N | Recorded steps (s) | Full train call (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 101 | -0.6540458679 | -0.6588159180 (472) | -0.6531068497 | 42.968 | 45.211 |
| 102 | -0.6558623505 | -0.6583009338 (423) | -0.6554457321 | 42.835 | 45.082 |
| 103 | -0.6505052948 | -0.6561011505 (461) | -0.6514660034 | 42.866 | 45.120 |

## Across-seed summary

| Metric | Value |
| --- | ---: |
| Final E/N, mean ± seed SD | -0.6534711711 ± 0.0027243749 |
| Last-10 E/N, mean ± seed SD | -0.6533395284 ± 0.0020000412 |
| Last-50 E/N, mean ± seed SD | -0.6530008428 ± 0.0024247271 |
| Sum of recorded optimizer-step time | 128.669 s |
| Sum of full train-call time | 135.413 s |
| Actual sequential launcher wall time | 140.319 s (2 min 20.3 s) |
| Median post-trace step time | 0.052119 s |
| GPU | NVIDIA GeForce RTX 4090 D |

These are finite-budget training trajectories. The three seeds permit a
descriptive across-seed SD, but no independent post-checkpoint evaluation or
formal inferential comparison was performed.
