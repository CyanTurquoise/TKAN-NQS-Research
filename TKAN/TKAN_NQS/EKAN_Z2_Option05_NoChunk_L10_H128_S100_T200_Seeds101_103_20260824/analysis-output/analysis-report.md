# Analysis report

## Analysis question

Does replacing the five option-5 SineKAN branches with Z2-equivariant EKAN branches change variational training performance under the locked L=10, H=128, 100-sample, 200-step protocol? The primary endpoint is the mean energy per site over steps 191-200. Lower is better. The independent paired unit is the random seed.

## Evidence inventory and validation

All 9 predeclared fresh runs are present: 3 arms x 3 seeds (101, 102, 103). Every run contains 200 ordered training rows, a parseable JSON-lines log, protocol JSON, result JSON, and a TensorFlow checkpoint. Every energy and runtime field is finite. Each training step records one 100-sample draw and one all-sample/all-200-bond local-energy evaluation over 20,000 connected rows. All arms use fixed grids and record no adaptive updates ([]). The separate core tests reproduce the pinned author's update and validate the pair-tied Z2-safe correction. A quarantined full-size diagnostic showed that repeated projected pseudoinverse refits destabilize this recurrent NQS after the second update, so adaptive refitting is excluded from the performance comparison rather than hidden behind a retry or numerical fallback.

All nine final checkpoints were restored into fresh model objects and rescored on fixed configurations. Scores were finite for every arm. The trained EKAN branches had zero observed pair-swap error. For the fully constrained NQS, the largest global-spin-flip error across seeds was `2.2888184e-5` in total log probability and `1.1444092e-5` in complex `log_psi`, within the declared float32 tolerance of `3e-5`. The drop-in model, as designed, did not satisfy global spin-flip invariance. Exact values are in `trained-model-verification.json`.

## Primary descriptive result

| Arm | Raw trainable parameters | Effective parameters | Trailing-10 energy/site, mean +/- SD | Final energy/site, mean +/- SD | Training time (s), mean +/- SD |
|---|---:|---:|---:|---:|---:|
| Option 5 baseline | 57828 | 57828 | -0.5173958473 +/- 0.0386344655 | -0.5210794703 +/- 0.0462015002 | 38.868 +/- 0.191 |
| Drop-in Z2 EKAN | 57608 | 56978 | -0.1214821609 +/- 0.0198822362 | -0.1279551252 +/- 0.0245561447 | 124.205 +/- 0.176 |
| Full Z2 EKAN | 57608 | 28804 | -0.2589245205 +/- 0.1529664199 | -0.2744939264 +/- 0.1628618674 | 142.218 +/- 0.872 |

The lowest observed three-seed mean primary endpoint was Option 5 baseline at -0.5173958473 energy/site. This is a descriptive ranking, not evidence of population-level superiority.

## Paired comparisons against option 5

Negative deltas favor the EKAN arm.

| Contrast | Paired mean delta | SD of paired delta | Cohen dz | Sign effect | Exhaustive bootstrap 95% interval | Wins / 3 | Exact sign-flip p | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dropin_z2_ekan - baseline | 0.3959136864 | 0.0210200276 | 18.835070 | -1.000000 | [0.3805349108, 0.4128835394] | 0 | 0.250000 | 0.500000 |
| full_z2_ekan - baseline | 0.2584713268 | 0.1153027087 | 2.241676 | -1.000000 | [0.1651941636, 0.3400353401] | 0 | 0.250000 | 0.500000 |

With only three pairs, the exact two-sided sign-flip test has very coarse resolution; even three same-direction differences cannot yield p < 0.05. The bootstrap intervals enumerate all 27 size-three resamples and are descriptive sensitivity summaries, not stable coverage guarantees.

## Runtime observation

The lowest observed mean training time was Option 5 baseline at 38.868 +/- 0.191 seconds (mean +/- SD, n=3). Runtime includes TensorFlow tracing in the first step; no arm performs an adaptive grid update.

## Interpretation boundary

The matched code path and artifact checks reduce workflow-confounding risk. They do not establish that every remaining difference is caused solely by sublayer suitability. Capacity is not matched (Option 5 baseline: 57828 raw, 57828 effective; Drop-in Z2 EKAN: 57608 raw, 56978 effective; Full Z2 EKAN: 57608 raw, 28804 effective); the full equivariant projection especially has fewer effective degrees of freedom. The architectures also have different initialization distributions and runtime kernels. Training-step observations are autocorrelated and are not counted as independent evidence.

## Claim Candidates

- Claim: `dropin_z2_ekan` had a higher observed seed-mean primary endpoint than option 5.
  - Source evidence: `seed-summary.csv` and `paired-contrasts.csv`.
  - Allowed wording: Across seeds 101-103, the paired mean difference was 0.3959136864 energy/site (new minus baseline).
  - Forbidden stronger wording: The EKAN arm is superior, statistically significant, robust across seeds, or generally better.
  - Uncertainty: Only three paired seeds were run; the interval and standardized inference are unstable.
  - Next check: Run a larger predeclared paired-seed study before making a winner claim.
  - Decision: weaken
- Claim: `full_z2_ekan` had a higher observed seed-mean primary endpoint than option 5.
  - Source evidence: `seed-summary.csv` and `paired-contrasts.csv`.
  - Allowed wording: Across seeds 101-103, the paired mean difference was 0.2584713268 energy/site (new minus baseline).
  - Forbidden stronger wording: The EKAN arm is superior, statistically significant, robust across seeds, or generally better.
  - Uncertainty: Only three paired seeds were run; the interval and standardized inference are unstable.
  - Next check: Run a larger predeclared paired-seed study before making a winner claim.
  - Decision: weaken
