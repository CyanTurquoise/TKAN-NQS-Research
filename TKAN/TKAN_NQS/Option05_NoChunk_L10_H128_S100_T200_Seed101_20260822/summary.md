# Option-5 full-batch comparison summary

## Material Passport

- Origin: isolated option-5 runtime comparison.
- Date: 2026-08-22.
- Model: frozen option 5, H128, five shallow SineKAN A4/D8/G8 branches,
  57,828 trainable parameters.
- Protocol: periodic Heisenberg L10, 100 samples/update, 200 updates, Adam
  `5e-4`, seed 101, no final evaluation.
- Modification: removed both sample and bond chunk loops; each update evaluates
  all 20,000 connected configurations in one scoring batch.
- Source status: former model, training CSV, and result JSON hashes remain exact.

## Outcome

| Metric | Former chunked | Full batch | Full-batch change |
|---|---:|---:|---:|
| Final energy/site | -0.58182076 | -0.57929733 | +0.00252342 |
| Last-10 mean energy/site | -0.56447290 | -0.56436605 | +0.00010684 |
| First compiled step | 139.488 s | 4.175 s | 33.41x faster |
| Mean post-trace step | 14.195 s | 0.174 s | 81.50x faster |
| Recorded training time | 2964.31 s | 38.84 s | 76.33x faster |

The last-10 energy difference is negligible relative to the approximately
0.0073–0.0075 across-row fluctuation in each last-ten window. In this single
seed, removing chunking preserved the observed optimization trajectory while
reducing recorded training time from 49.4 minutes to 38.8 seconds.

This is descriptive evidence from one stochastic trajectory per implementation.
It does not prove equivalent energies or the same speedup for other seeds,
lattice sizes, sample counts, hidden widths, or hardware. Full-batch execution
completed without an out-of-memory failure at this exact L10/H128/S100 setting.

## Artifacts

- `analysis-output/comparison-summary.csv`: exact comparison table.
- `analysis-output/comparison.json`: machine-readable differences and speedups.
- `analysis-output/analysis-report.md`: evidence and claim boundary.
- `analysis-output/figures/figure-01-energy-and-total-time.*`: main comparison.
- `analysis-output/figures/figure-02-step-time.*`: trace and steady-state timing.
- `results/option05_no_chunk_seed101_20260822/option_05_wide_sine_no_chunk/`:
  200-row training CSV, protocol, result, log, and TensorFlow checkpoint.
