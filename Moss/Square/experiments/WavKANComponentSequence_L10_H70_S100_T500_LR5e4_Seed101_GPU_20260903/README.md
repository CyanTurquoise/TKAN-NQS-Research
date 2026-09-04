# Periodic Moss WavKAN component sequence

This copy-on-write experiment keeps the periodic Moss H70 wavefunction and
training workflow fixed while testing three independent, single-location
WavKAN substitutions.

| Arm | Only replaced map | Input/output | Expected trainables |
| --- | --- | --- | ---: |
| `original_moss_h70` | none | original `MDPeriodic` | 60,344 |
| `wavkan_candidate_W` | candidate `W` | `[B,288] -> [B,70]` | 100,664 |
| `wavkan_update_Wg` | update-gate `Wg` | `[B,288] -> [B,70]` | 100,664 |
| `wavkan_carry_Wmerge` | carried-state `Wmerge` | `[B,280] -> [B,70]` | 99,544 |

The three WavKAN arms are independent rather than cumulative. Candidate bias
`b`, update bias `bg`, the outer `tanh`/`sigmoid`, four-direction state routing,
probability and phase heads, periodic scan, sampler, scorer, Hamiltonian, and
VMC workflow stay in their original locations.

Each replacement is one real-Morlet WavKAN map with one wavelet per scalar
edge (`M=1`, `omega0=5`). Scale is initialized directly to one, translation to
zero, and wavelet weights uniformly on
`[-1/sqrt(input_dim), +1/sqrt(input_dim)]`. There is no WavKAN output bias,
BatchNorm, base branch, epsilon scale repair, fallback, retry, or added
clipping. Original Moss's existing probability floor and optimizer gradient
clipping remain unchanged. Training passes `chunk_size=None`, so all 100
samples and all 200 bonds are evaluated in one call.

## Locked protocol

- Periodic `10 x 10`, H70, nearest-neighbour AF Heisenberg with `J=1`.
- 100 samples per update and 500 Adam updates at constant learning rate `5e-4`.
- Seed 101 and a complex wavefunction.
- Marshall sign, U(1), C4v, parity, and annealing disabled.
- Probability floor `[1e-10,1]` and elementwise gradient clipping `[-10,10]`,
  inherited from unmodified Moss behavior.
- One fresh process per arm, sequentially on the same visible CUDA GPU.
- The energy in row `k` is sampled before optimizer update `k`; the final
  checkpoint is after update 500.
- No independent post-checkpoint evaluation is required by the initial
  analysis.

## Isolation and audit layout

Every arm owns a configured isolated source copy: the control is under
`arms/original_moss/source/`, and the three replacements are under directories
matching their arm names. Preserved Moss files must remain byte-identical to
their originals, while intentional changes and every runner/protocol file are
recorded by SHA-256. The original Moss checkout is not modified.

Pre-run tests must verify the four-spin/four-hidden interface, output shape,
exact parameter counts, autoregressive prefix causality, batch independence,
probability normalization, a finite one-step VMC update, checkpoint roundtrip,
and that each WavKAN arm changes only its declared map while every unmentioned
Moss tensor path remains paired.

## Commands

Run from this directory:

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-wavkan-components \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-wavkan-components \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/moss_wavkan_component_sequence_l10_h70_seed101_gpu1_20260903

MPLCONFIGDIR=/tmp/moss-wavkan-components-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/moss_wavkan_component_sequence_l10_h70_seed101_gpu1_20260903
```

The analyzer requires all four `protocol.json`, `result.json`,
`initialization.json`, 500-row `training.csv`, source manifests, and final
checkpoints. It writes combined and summary CSV/JSON files,
direct-to-original contrasts, a protocol/source audit, an analysis report,
statistics appendix, figure catalog, and five figures in SVG, PDF, 600-dpi PNG,
and 600-dpi TIFF.

## Completed result

All four arms completed 500 updates on GPU 1 without an OOM, non-finite row,
retry, fallback, or active chunk path. Pre-run validation passed 26 tests.

| Arm | Last-10 E/N | Difference from original | Recorded time |
| --- | ---: | ---: | ---: |
| Original Moss | -0.65321245 | -- | 64.26 s |
| Candidate `W` WavKAN | -0.65828516 | -0.00507271 | 1,926.49 s |
| Update `Wg` WavKAN | -0.65592606 | -0.00271362 | 1,822.64 s |
| Carry `Wmerge` WavKAN | -0.65695039 | -0.00373794 | 1,825.07 s |

Candidate-only gives the largest last-10 and last-50 reduction in this run.
All three variants are much slower and have 1.65--1.67 times as many trainable
parameters as original Moss. These are descriptive one-seed training-trajectory
results, not independent evaluation or statistical evidence across seeds.
