# Position-conditioned option-5 comparison

## Analysis question

Under the locked L10, H128, 100-sample, 200-step, Adam `5e-4`, seed-101,
full-batch protocol, does adding the current site's normalized absolute XY position
change option-5 training energy and runtime?

## Evidence boundary

There is one stochastic trajectory per arm. The 200 training rows are ordered,
autocorrelated optimizer states, not independent replicates. No significance test,
across-seed confidence interval, or general architecture ranking is valid.

## Descriptive results

| Arm | Parameters | Final E/site | Best E/site | Last-10 mean | Last-50 mean | Training time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Former option 5 | 57,828 | -0.57929733 | -0.57929733 | -0.56436605 | -0.55963687 | 38.835 |
| Option 5 + XY | 58,636 | -0.47256405 | -0.47360752 | -0.46654316 | -0.40163379 | 39.035 |

Position minus former:

- Final energy/site: `+0.10673328`.
- Best energy/site: `+0.10568981`.
- Last-10 mean energy/site: `+0.09782290`.
- Last-50 mean energy/site: `+0.15800308`.
- Parameters: `+808`.
- Training-time ratio: `1.005x`.
- Post-trace median step-time ratio: `1.008x`.

## Interpretation

The position-conditioned arm has a higher observed last-10 training energy
than the former arm under seed 101. This is a descriptive finite-budget result.
Adding XY also changes input-kernel fan-in and its initialized weights, so this
comparison does not isolate coordinate information from the associated
initialization/parameterization change.

## Claim candidate

- Claim: Under this one-seed locked protocol, adding normalized current-site XY
  produced the reported numerical change in the observed training trajectory.
- Allowed wording: describe the seed-101 final, best, trailing-window, and timing
  differences exactly.
- Forbidden wording: XY significantly or generally improves/degrades TKAN_NQS.
- Uncertainty: no seed replication and no independent final evaluation.
- Next check: replicate the locked two-arm comparison across predeclared seeds.
- Decision: keep as a provisional screening result.
