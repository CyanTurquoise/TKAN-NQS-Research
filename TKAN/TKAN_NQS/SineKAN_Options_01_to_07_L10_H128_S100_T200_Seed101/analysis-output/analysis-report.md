# Descriptive analysis of seven TKAN_NQS options

## Analysis question

Under the locked L=10, H=128, 100-samples/update, 200-row, seed-101 Heisenberg protocol, what training trajectories were observed for the seven prespecified structural options?

## Evidence boundary

There is exactly one seed per option. The 200 rows within a trajectory are temporally dependent optimization observations, not independent replicates. This report is descriptive only: it contains no significance test, confidence interval across runs, or architecture-wide superiority claim.

## Numeric summary

| Option | Parameters | First E/site | Final E/site | Best E/site | Last-10 mean | Final-first |
|---|---:|---:|---:|---:|---:|---:|
| option_01_independent_init | 52,438 | 0.47582489 | -0.16059822 | -0.17471006 | -0.15762871 | -0.63642311 |
| option_02_wide_spline | 57,388 | 0.45916103 | -0.49271542 | -0.50425014 | -0.49057477 | -0.95187645 |
| option_03_sine_phase_head | 55,254 | 0.47384289 | -0.16130995 | -0.18680012 | -0.16629678 | -0.63515284 |
| option_04_shallow_sine | 52,538 | 0.48836166 | -0.38612698 | -0.38997807 | -0.37850996 | -0.87448864 |
| option_05_wide_sine | 57,828 | 0.49147282 | -0.58182076 | -0.58182076 | -0.56447290 | -1.07329357 |
| option_06_hybrid | 57,652 | 0.48869717 | -0.49351215 | -0.49733067 | -0.49103833 | -0.98220932 |
| option_07_deep_sine | 56,128 | 0.49625336 | -0.52699196 | -0.53858841 | -0.52809034 | -1.02324532 |

## Observed one-seed comparisons

- Lowest row-200 energy: `option_05_wide_sine` (-0.58182076/site).
- Lowest energy observed anywhere in the 200 rows: `option_05_wide_sine` (-0.58182076/site).
- Largest observed decrease from row 1 to row 200: `option_05_wide_sine` (-1.07329357/site).
- These three descriptive criteria need not select the same option and none estimates seed-to-seed robustness.

## Claim candidates

- Claim:
  - Source evidence: the 1,400 raw rows in `combined_training.csv` and the seven completed checkpoints.
  - Allowed wording: "In seed 101 under the locked 200-row protocol, option X reached the lowest observed final (or best) energy."
  - Forbidden stronger wording: "Option X significantly outperforms the other architectures" or "Option X is generally better."
  - Uncertainty: initialization and Monte Carlo variation were not replicated across seeds.
  - Next check: repeat the locked protocol over multiple predeclared seeds and compare seed-level endpoints.
  - Decision: keep only as a bounded one-seed observation.

## Interpretation

The figures answer whether each option moves away from its initialization during this finite optimization budget. They do not establish convergence, ground-state accuracy, or a general architectural ranking. The next decision should use both endpoint quality and trajectory behavior to select a small number of options for a multi-seed test.
