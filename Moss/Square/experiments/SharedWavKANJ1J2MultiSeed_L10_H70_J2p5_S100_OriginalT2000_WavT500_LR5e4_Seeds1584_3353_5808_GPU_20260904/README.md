# Three-seed J1-J2 original-Moss extension

This isolated sequence repeats the validated periodic square J1-J2 comparison
with three newly selected seeds shared by every model:

```text
seeds = 1584, 3353, 5808
J1 = 1
J2 = 0.5
```

The seeds were drawn without replacement from integers 1000--9999 using
`secrets.SystemRandom`, then sorted only for execution order. The exact
selection record is saved in `seed-selection.json`.

## Requested step budgets

| Arm | Only replaced map | Trainables | Updates per seed |
| --- | --- | ---: | ---: |
| `original_moss_h70` | none | 60,344 | 2,000 |
| `wavkan_candidate_W` | candidate `W` | 60,484 | 500 |
| `wavkan_update_Wg` | update `Wg` | 60,484 | 500 |
| `wavkan_carry_Wmerge` | carry `Wmerge` | 60,484 | 500 |

The 2,000-update extension applies only to original Moss. Consequently, the
analysis reports two distinct comparisons:

1. Matched-step: all models through update 500.
2. Requested endpoints: original Moss at update 2,000 versus WavKAN at update
   500.

These must not be interpreted as the same causal contrast.

## Conditions preserved

- Periodic 10 x 10 square, H70, 100 samples/update, Adam, constant LR `5e-4`.
- Complex wavefunction; Marshall, U(1), C4v, parity, and annealing disabled.
- Original probability floor `[1e-10,1]` and gradient clipping `[-10,10]`.
- J1-J2 local energy with 200 J1 bonds and 200 J2 diagonal bonds.
- One full `100 x 400` connected-state call per update.
- `chunk_size=None`; no retry, fallback, repair, or automatic batch reduction.
- Independent sequential processes on physical GPU 1.

Every model source is byte-identical to the preceding J1-J2 sequence. For each
seed, a canonical original-Moss initialization snapshot supplies every retained
tensor to all four arms. Candidate and update WavKAN amplitudes are initialized
identically within a seed; WavKAN amplitude seeds follow `run_seed + 3000` and
differ across the three run seeds.

## Figure contract

Each seed receives a separate five-figure bundle in SVG, PDF, 600-dpi PNG, and
600-dpi TIFF. Aggregate plots report means and sample SD across the three
seeds. No p-values are planned for `n=3`, and no independent post-checkpoint
evaluation is added because all other conditions remain as before.

## Commands

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B \
  prepare_initializations.py

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/moss-j1j2-multiseed-tests \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 PYTHONDONTWRITEBYTECODE=1 \
MPLCONFIGDIR=/tmp/moss-j1j2-multiseed-run \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/moss_shared_wavkan_j1j2_multiseed_20260904

MPLCONFIGDIR=/tmp/moss-j1j2-multiseed-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/moss_shared_wavkan_j1j2_multiseed_20260904
```

Status updated 2026-09-05: all 12 production runs completed, the aggregate
analysis retained all 10,500 rows, and the final report is at
`results/moss_shared_wavkan_j1j2_multiseed_20260904/analysis/analysis-report.md`.
The 36 pre-run tests passed before production.
