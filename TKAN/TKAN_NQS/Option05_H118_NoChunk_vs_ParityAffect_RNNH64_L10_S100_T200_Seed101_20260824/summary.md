# Option-5 H118 versus parityAffect RNN H64 summary

## Material Passport

- Date: 2026-08-24.
- System: periodic L10 square Heisenberg model.
- Protocol: 100 samples/update, 200 updates, Adam `5e-4`, seed 101.
- Runtime: all 100 samples and 200 bonds evaluated together.
- Constraints: Marshall off, U(1) off, C4v off; no final evaluation.
- Execution order: TKAN H118 completed before RNN H64 started.
- Source status: imported model/runtime hashes remain unchanged.

## Outcome

| Metric | Option-5 TKAN H118 | parityAffect RNN H64 | TKAN minus RNN |
|---|---:|---:|---:|
| Trainable parameters | 49,908 | 50,564 | -656 (-1.297%) |
| Final energy/site | -0.52556679 | -0.46941227 | -0.05615452 |
| Best energy/site | -0.54066437 | -0.46994667 | -0.07071770 |
| Last-10 mean energy/site | -0.52696869 | -0.46570961 | -0.06125908 |
| Last-10 row SD | 0.00275620 | 0.00233942 | — |
| First compiled step | 4.163 s | 63.043 s | — |
| Mean post-trace step | 0.170 s | 0.049 s | TKAN 3.44x slower |
| Recorded 200-step time | 38.031 s | 72.885 s | TKAN 1.92x faster |

In this single seed, the nearly parameter-matched TKAN reaches a substantially
lower late training energy. The RNN improves faster early and is faster per
steady-state update, but it plateaus higher and has a much larger first-trace cost.

This is a finite-budget, one-seed training comparison rather than evidence of
general superiority. The next valid confirmation is the identical two-arm protocol
over multiple predeclared seeds, followed by an independent evaluation if requested.

## Artifacts

- `analysis-output/comparison-summary.csv`: exact numeric table.
- `analysis-output/comparison.json`: machine-readable deltas.
- `analysis-output/analysis-report.md`: evidence and claim boundary.
- `analysis-output/figures/figure-01-energy-comparison.*`: training curves and endpoints.
- `analysis-output/figures/figure-02-time-and-parameters.*`: timing and capacity.
- `results/h118_vs_rnnh64_seed101_20260824/`: both training CSVs, protocols,
  checkpoints, result JSON files, and logs.
