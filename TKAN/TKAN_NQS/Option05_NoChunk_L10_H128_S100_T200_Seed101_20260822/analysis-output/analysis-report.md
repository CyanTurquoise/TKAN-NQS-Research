# Option-5 chunking comparison

## Analysis question

Under the same L10, H128, 100-sample, 200-step, learning-rate `5e-4`, seed-101
protocol, how does evaluating every sample and bond together affect option-5
energy optimization and recorded training time?

## Evidence boundary

There is one stochastic trajectory per implementation. Training rows are ordered,
autocorrelated optimizer states rather than independent replicates. Results are
descriptive; no significance test or across-seed confidence interval is valid.

## Descriptive results

| Implementation | Final E/site | Best E/site | Last-10 mean | Total time (s) | Post-trace s/step |
|---|---:|---:|---:|---:|---:|
| Former chunked | -0.58182076 | -0.58182076 | -0.56447290 | 2964.31 | 14.1951 |
| Full batch | -0.57929733 | -0.57929733 | -0.56436605 | 38.84 | 0.1742 |

- Full-batch minus chunked final energy: `+0.00252342/site`.
- Full-batch minus chunked last-10 mean: `+0.00010684/site`.
- Recorded total-time speedup: `76.331x`.
- Mean post-trace step-time speedup: `81.500x`.

## Claim candidate

- Allowed wording: in seed 101 under this locked protocol, full-batch evaluation
  changed the observed energy trajectory by the reported descriptive amount and
  changed recorded training time by the reported factor.
- Forbidden wording: removing chunking significantly improves energy or is always
  faster for arbitrary lattice sizes, sample counts, hardware, or seeds.
- Next check: repeat both implementations across predeclared seeds using identical
  hardware and process isolation.
