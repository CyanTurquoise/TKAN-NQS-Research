## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-08-20
- Verification Status: UNVERIFIED
- Version Label: exp_result_v1

## Experiment Result

- **ID**: matched_l6_seed101_100steps_20260820
- **Type**: training
- **Status**: completed
- **Command**: `./scripts/run_comparison.sh matched_l6_seed101_100steps_20260820`
- **Working Directory**: isolated matched-comparison project
- **Duration**: 837.32 seconds to the slower completed arm
- **Exit Code**: 0

### Output Files

| File | Content |
| --- | --- |
| `results/.../rnn_h64/training.csv` | complete 100-step H64 RNN curve |
| `results/.../tkan_h128/training.csv` | complete 100-step corrected H128 TKAN curve |
| `results/.../*/result.json` | protocol, energy summary, runtime, GPU device |
| `results/.../*/checkpoint/` | final model and optimizer state |
| `analysis-output/combined_training.csv` | all 200 plotted observations |
| `analysis-output/figures/` | SVG/PDF/TIFF/PNG comparison figures |

### Output Summary

Both GPU runs completed. The RNN final energy was `-0.52282498/site`; the
corrected five-branch TKAN final energy was `-0.06534080/site`. TKAN crossed
below zero near update 70 but remained higher throughout the late training
window. These reported row-100 energies are measured immediately before update
100; the saved checkpoints are after update 100 and were not re-evaluated.

### Anomalies Detected

- First-update TensorFlow graph tracing dominated startup time for both arms.
- Corrected TKAN post-trace updates were approximately 8.2 times slower.
- One seed prevents an architecture-level inference or reproducibility verdict.
