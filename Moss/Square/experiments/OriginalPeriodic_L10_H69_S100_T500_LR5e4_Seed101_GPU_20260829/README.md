# Original Moss periodic L10 one-seed CUDA diagnostic

This isolated experiment preserves the original `Moss/Square` implementation.
The seven files in `source/` are byte-identical copies; TensorFlow 2.17 runs
them through legacy Keras so the historical `get_initial_state(..., dtype=...)`
call remains valid without editing `RNN.py`.

## Locked protocol

| Field | Value |
| --- | ---: |
| Lattice | periodic `10 x 10` square |
| Model | original `periodic_cMDRNNWavefunction` / `MDPeriodic` |
| Hidden width | `H=69` |
| Trainable parameters | `58,654` |
| Samples/update | `100` |
| Adam updates | `500` |
| Learning rate | constant `5e-4` |
| Seed | `101` |
| Complex phase | enabled |
| Marshall sign | disabled |
| U(1) magnetization mask | disabled |
| C4v lattice averaging | disabled |
| Spin parity | disabled |
| Original gradient clipping | enabled at `[-10, 10]` |
| Local energy | all 100 samples by all 200 periodic bonds |

`H=69` is the nearest integer hidden width to 58,000 parameters under the
complex periodic formula `12H^2 + 22H + 4`; it gives 58,654 parameters.

## Commands

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/moss-smoke \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/moss-run \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_experiment.py \
  --output results/original_moss_periodic_l10_h69_s100_t500_lr5e4_seed101_gpu0_20260829

MPLCONFIGDIR=/tmp/moss-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/original_moss_periodic_l10_h69_s100_t500_lr5e4_seed101_gpu0_20260829
```

The runner writes `protocol.json`, every training row in `training.csv`,
`result.json`, original NumPy logs, TensorFlow checkpoints, CUDA metadata, and
per-step timing. The analyzer validates the 500-row result and exports PNG,
PDF, and SVG energy and timing figures.
