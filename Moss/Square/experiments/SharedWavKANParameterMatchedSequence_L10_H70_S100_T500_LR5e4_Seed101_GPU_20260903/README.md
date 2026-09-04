# Shared-WavKAN parameter-matched Moss sequence

This copy-on-write experiment keeps periodic Moss at H70 and tests the same
three independent replacement locations as the preceding full per-edge WavKAN
sequence. The only new architectural constraint is parameter sharing inside
each WavKAN layer:

```text
amplitude[o,i]     remains independent for every edge
scale[o,1]         is shared by all input edges entering output o
translation[o,1]   is shared by all input edges entering output o
```

For input width `I` and output width `O=70`, each replacement contains
`I*O + 2*O` trainables. Consequently all three shared-WavKAN arms contain
exactly 60,484 trainables, only 140 (0.232%) above original Moss's 60,344.

| Arm | Only replaced map | WavKAN tensor shapes | Total trainables |
| --- | --- | --- | ---: |
| `original_moss_h70` | none | none | 60,344 |
| `wavkan_candidate_W` | candidate `W` | amplitude `[70,288]`; scale/shift `[70,1]` | 60,484 |
| `wavkan_update_Wg` | update `Wg` | amplitude `[70,288]`; scale/shift `[70,1]` | 60,484 |
| `wavkan_carry_Wmerge` | carry `Wmerge` | amplitude `[70,280]`; scale/shift `[70,1]` | 60,484 |

The three replacements are independent, not cumulative. Candidate bias `b`,
update bias `bg`, outer `tanh`/`sigmoid`, four-direction routing, readout heads,
periodic scan, sampler, scorer, Hamiltonian, and VMC workflow remain in their
original locations. Every retained Moss tensor is assigned bitwise from the
same canonical seed-101 snapshot before training.

Each replacement uses one real Morlet wavelet (`omega0=5`) per edge. It adds no
output bias, BatchNorm, base path, epsilon, clamp, repair, retry, or chunking.
The original Moss probability floor and gradient clipping remain because they
belong to the unchanged baseline workflow. Training passes `chunk_size=None`.

## Locked protocol

- Periodic 10 x 10 AF Heisenberg square lattice, H70, `J=1`, 200 bonds.
- 100 samples/update, 500 Adam updates, constant learning rate `5e-4`.
- Seed 101, complex wavefunction.
- Marshall, U(1), C4v, parity, and annealing disabled.
- Original probability floor `[1e-10,1]` and gradient clipping `[-10,10]`.
- One full 100-sample by 200-bond local-energy call; no active chunks.
- Fresh independent process per arm, sequentially on GPU 1.
- One training seed; results are descriptive and not inferential.

## Commands

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-shared-wavkan-tests \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-shared-wavkan-run \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/moss_shared_wavkan_parameter_matched_l10_h70_seed101_gpu1_20260903

MPLCONFIGDIR=/tmp/moss-shared-wavkan-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/moss_shared_wavkan_parameter_matched_l10_h70_seed101_gpu1_20260903
```

The analyzer writes complete CSV/JSON summaries, direct-to-original contrasts,
source/protocol audits, and five figures in SVG/PDF/600-dpi PNG/TIFF.

## Completed result

All four arms completed 500 updates on GPU 1 without an OOM, non-finite row,
retry, fallback, or active chunk path. Validation passed 27 tests.

| Arm | Parameters | Last-10 E/N | Difference from original | Recorded time |
| --- | ---: | ---: | ---: | ---: |
| Original Moss | 60,344 | -0.65258155 | -- | 43.09 s |
| Candidate shared WavKAN | 60,484 | -0.65798502 | -0.00540347 | 1,756.84 s |
| Update shared WavKAN | 60,484 | -0.65630934 | -0.00372779 | 1,755.13 s |
| Carry shared WavKAN | 60,484 | -0.64940565 | +0.00317590 | 1,715.37 s |

Candidate and update sharing retain an improvement relative to their fresh Moss
control, while carry sharing underperforms. Relative to the preceding full
per-edge variants, sharing removes 39.2--39.9% of their parameters; it preserves
the candidate/update effect but reverses the carry effect in this one-seed run.

These are descriptive finite-budget training trajectories. They are not
independent checkpoint evaluation or evidence of a seed-general ranking.
