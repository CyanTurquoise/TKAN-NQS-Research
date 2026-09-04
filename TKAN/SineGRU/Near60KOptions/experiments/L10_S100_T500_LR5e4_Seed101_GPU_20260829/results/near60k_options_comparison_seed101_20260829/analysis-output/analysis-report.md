# Near-60K SineGRU one-seed comparison

The two options were tested against the parent under the same periodic L=10,
100-sample, 500-step, Adam 5e-4, seed-101 complex-wavefunction protocol. All
Marshall/U(1)/C4v/parity and gradient/probability clipping options were off.

| Model | H | D | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Time (s) | Median later step (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 64 | 8 | 56,540 | -0.5000183487 | -0.5166176605 | -0.4997217293 | -0.4994587517 | 157.967 | 0.1507 |
| Branch D12 | 64 | 12 | 59,880 | -0.4992245102 | -0.5028824234 | -0.4996015167 | -0.4995295219 | 162.723 | 0.1569 |
| Hidden H66 | 66 | 8 | 59,832 | -0.4994791412 | -0.5060764694 | -0.4998883934 | -0.4997487984 | 161.233 | 0.1539 |

The lowest one-seed last-10 training metric is `hidden_h66`. Relative to the
parent, Branch D12 changes it by
`+0.0001202126/site`, while Hidden H66
changes it by `-0.0001666641/site`.

## Claim candidate

- Claim: Under this exact one-seed finite-budget protocol, Branch D12 and Hidden
  H66 changed the parent last-10 training energy by the values reported above.
  - Source evidence: three complete 500-row trajectories and Figure 3.
  - Allowed wording: descriptive parameter-allocation comparison for seed 101.
  - Forbidden stronger wording: statistically significant superiority or a
    general conclusion that branch or hidden widening is more expressive.
  - Uncertainty: one seed, correlated optimizer steps, and no independent
    post-checkpoint evaluation.
  - Next check: replicate the retained option and parent with matched seeds.
  - Decision: keep only as a finite-budget screening result.
