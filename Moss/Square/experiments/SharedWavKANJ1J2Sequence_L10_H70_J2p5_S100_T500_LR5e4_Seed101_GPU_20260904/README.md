# J1-J2 shared-WavKAN Moss sequence

This isolated experiment copies the validated H70 original/shared-WavKAN
sequence and changes only the VMC local-energy Hamiltonian:

```text
H = J1 * sum_<ij> Si.Sj + J2 * sum_<<ij>> Si.Sj
J1 = 1
J2 = 0.5
```

Periodic `H1` contains the 200 horizontal/vertical nearest-neighbour bonds of
the 10 x 10 square. Periodic `H2` contains 200 next-nearest-neighbour bonds,
covering both diagonal directions. The full unchunked local-energy call scores
100 samples across all 400 bonds, or 40,000 connected configurations.

All model source remains identical to the preceding parameter-matched sequence:

| Arm | Only replaced map | Trainables |
| --- | --- | ---: |
| `original_moss_h70` | none | 60,344 |
| `wavkan_candidate_W` | candidate `W` | 60,484 |
| `wavkan_update_Wg` | update `Wg` | 60,484 |
| `wavkan_carry_Wmerge` | carry `Wmerge` | 60,484 |

Each WavKAN layer retains independent edge amplitudes and one scale/translation
per output. Every unmentioned Moss tensor is restored bitwise from the same
canonical seed-101 initialization snapshot.

## Locked conditions

- Periodic 10 x 10 square, H70, 100 samples/update, 500 Adam updates.
- Constant learning rate `5e-4`, seed 101, complex wavefunction.
- Marshall, U(1), C4v, parity, and annealing disabled.
- Original probability floor `[1e-10,1]` and gradient clipping `[-10,10]`.
- `chunk_size=None`; no retry, fallback, repair, or automatic batch reduction.
- Sequential fresh processes on GPU 1.
- One training seed; conclusions are descriptive.

At `J2/J1=0.5`, classical Néel and stripe product states both have
`E/N=-0.25`; figures use this as a visual reference only.

## Completed result

All four arms completed 500 finite updates. The table reports training-row
energies; lower is better.

| Arm | Parameters | Final E/N | Best E/N (step) | Last-10 E/N | Delta last-10 vs original |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 60,344 | -0.42852367 | -0.43159348 (493) | -0.42866120 | -- |
| Shared WavKAN candidate `W` | 60,484 | -0.46972645 | -0.47143120 (495) | -0.46823758 | -0.03957638 |
| Shared WavKAN update `Wg` | 60,484 | -0.43377316 | -0.43575672 (457) | -0.42966502 | -0.00100382 |
| Shared WavKAN carry `Wmerge` | 60,484 | -0.43097885 | -0.43699852 (424) | -0.43215224 | -0.00349105 |

For this one-seed, 500-update comparison, the candidate-map replacement is
the only arm with a large sustained improvement. The update and carry changes
are small relative to it. These are descriptive training results, not an
independent ground-state benchmark or a between-seed statistical conclusion.

The original launcher was interrupted after update step 300. The update-gate
arm resumed from its saved step-300 checkpoint and continued at step 301 with
the same optimizer, logger, learning rate, and temperature. The carry arm was
started fresh. An unrelated GPU workload overlapped the later carry steps, so
its energy trajectory remains usable but its total runtime is not a clean
implementation comparison. See the
[execution notes](results/moss_shared_wavkan_j1j2_j2p5_l10_h70_seed101_gpu1_20260904/execution-notes.md)
for the audit trail.

## Commands

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-j1j2-tests \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B -m pytest \
  -p no:cacheprovider tests -q

TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/moss-j1j2-run \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/moss_shared_wavkan_j1j2_j2p5_l10_h70_seed101_gpu1_20260904

MPLCONFIGDIR=/tmp/moss-j1j2-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/moss_shared_wavkan_j1j2_j2p5_l10_h70_seed101_gpu1_20260904
```

Status: complete. Validation: 35 tests passed; 2,000/2,000 analysis rows were
retained; source, protocol, initialization, and checkpoint audits passed.
