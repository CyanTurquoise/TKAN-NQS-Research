# HiddenProjection one-seed matched comparison

## Analysis question

Does adding an independent `[256,4]` spatial-hidden projection to each of the
five SineKAN branches change the finite-budget training energy or runtime of the
parent SineGRU under an otherwise identical seed-101 protocol?

Both runs use periodic L=10, H=64, A=4, D=8, G=8, 100 samples/update, 500 Adam
updates, learning rate 5e-4, a learned complex phase head, and no Marshall,
U(1), C4v, parity, clipping, fallback, or independent checkpoint evaluation.
All matched protocol fields, source hashes, 500-row sequences, finite values,
monotonic clocks, and checkpoint files passed validation.

## Exact numeric summary

| Model | Parameters | Final E/site | Best single row | Best 10-step mean | Last-10 mean | Last-50 mean | Training time (s) | Later step median (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Parent | 56,540 | -0.5000183487 | -0.5166176605 | -0.5011772499 | -0.4997217293 | -0.4994587517 | 157.967 | 0.1507 |
| HiddenProjection | 61,660 | -0.4980904388 | -0.5833069992 | -0.5046912842 | -0.4983506088 | -0.4985728531 | 180.015 | 0.1727 |

## Key observations

- HiddenProjection is `0.0013711205/site` higher than the parent on
  the predeclared last-10 training metric (`hidden - parent = +0.0013711205`).
- It adds exactly `5,120` trainables: 1,024 per
  branch across five branches.
- Recorded training time is `1.140x` the parent, while mean
  post-trace step time is `1.145x` the parent.
- The minimum single training row is descriptive Monte Carlo output, not a
  checkpoint evaluation or an independent estimate. For HiddenProjection,
  step 315 has
  E/N=-0.583307, but its
  within-step local-energy SD is
  0.883032/site and its
  gradient norm is 2157.443.
  This high-variance row also drives the minimum trailing 10-step mean, so
  neither minimum is used to choose the variant.

These observations do not establish improvement or degradation in expected
performance. There is only one independent seed per model, and the 500 rows are
correlated optimizer states rather than 500 replicates.

## Claim Candidates

- Claim: Under this exact one-seed finite-budget protocol, adding hidden-state
  projections changed the last-10 training energy by `+0.0013711205/site`
  relative to the matched parent.
  - Source evidence: two complete 500-row CSV files and Figure 3.
  - Allowed wording: descriptive matched-seed training result.
  - Forbidden stronger wording: statistically significant improvement,
    statistically significant degradation, or a general expressivity claim.
  - Uncertainty: one seed, correlated training rows, stochastic local-energy
    estimates, and no independent post-checkpoint evaluation.
  - Next check: matched multi-seed runs followed by fixed-checkpoint evaluation
    using fresh samples.
  - Decision: keep only as a finite-budget ablation result.
