# Original Moss periodic H=70 three-seed CUDA diagnostic

This experiment preserves the original `Moss/Square` implementation. The
seven files under `source/` are byte-identical copies. TensorFlow 2.17 uses
legacy Keras so the historical `get_initial_state(..., dtype=...)` call runs
without changing the model source.

## Locked protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` square |
| Model | original `periodic_cMDRNNWavefunction` / `MDPeriodic` |
| Hidden width | `H=70` |
| Trainable parameters | `60,344` |
| Samples/update | `100` |
| Adam updates | `500` per seed |
| Learning rate | constant `5e-4` |
| Seeds | `101`, `102`, `103` |
| Complex phase | enabled |
| Marshall sign | disabled |
| U(1) magnetization mask | disabled |
| C4v lattice averaging | disabled |
| Spin parity | disabled |
| Original gradient clipping | enabled at `[-10, 10]` |
| Local energy | all 100 samples by all 200 periodic bonds |
| Execution | sequential on the same CUDA GPU for comparable timing |

The exact complex periodic count is `12H^2 + 22H + 4 = 60,344` at `H=70`.

## Commands

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/moss-h70-smoke \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/moss-h70-run \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/original_moss_periodic_l10_h70_s100_t500_lr5e4_seeds101_102_103_gpu0_20260829

MPLCONFIGDIR=/tmp/moss-h70-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/original_moss_periodic_l10_h70_s100_t500_lr5e4_seeds101_102_103_gpu0_20260829
```

Each seed directory contains `protocol.json`, `training.csv`, `result.json`,
original NumPy logs, checkpoints, CUDA metadata, and per-step timing. The
aggregate analysis saves a three-seed curve CSV, per-seed summary table,
JSON/Markdown report, and PNG/PDF/SVG energy and timing figures.
