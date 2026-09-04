# ResidualAdded one-seed matched comparison

The ResidualAdded model differs from the parent only by two zero-initialized
`[8,64]` affine spin residual matrices (`+1,024` trainable parameters). Both
runs use periodic L=10, 100 samples/update, 500 Adam updates, learning rate
5e-4, seed 101, a complex phase head, and no Marshall/U(1)/C4v/parity or
gradient/probability clipping.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Time (s) | Median later step (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 56,540 | -0.5000183487 | -0.5166176605 | -0.4997217293 | -0.4994587517 | 157.967 | 0.1507 |
| ResidualAdded | 57,564 | -0.4996010590 | -0.5147605896 | -0.4995709038 | -0.4996104851 | 165.780 | 0.1574 |

ResidualAdded is `0.0001508255/site` higher than the parent on the
predeclared last-10 training metric. Its recorded training-time ratio is
`1.049x`.

## Claim candidate

- Claim: Under this exact one-seed finite-budget protocol, adding the direct
  affine spin residual changed the last-10 training energy by
  `+0.0001508255/site` relative to the matched parent.
  - Source evidence: both complete 500-row CSV files and Figure 2.
  - Allowed wording: descriptive matched-seed training result.
  - Forbidden stronger wording: statistically significant improvement or a
    general expressivity/performance conclusion.
  - Uncertainty: one seed, correlated optimizer steps, and no independent
    post-checkpoint evaluation.
  - Next check: repeat matched seeds and evaluate fixed checkpoint samples.
  - Decision: keep only as a finite-budget ablation result.
