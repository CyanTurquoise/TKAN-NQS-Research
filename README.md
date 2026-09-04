# Private TKAN-NQS research archive

> Private unpublished research snapshot, prepared on 2026-09-05. Keep this
> repository private and share it only with explicitly authorized collaborators.

## Start here

This repository studies whether TKAN, SineKAN, WavKAN, and related recurrent
nonlinear maps can improve autoregressive neural quantum states for square-
lattice spin systems while preserving the successful spatial recurrence of the
Moss baseline.

Read [the full GPT Pro handoff](GPT_PRO_PROJECT_HANDOFF_2026-09-05.md) first.
It explains every substantive model family, the experiment protocols, result
trends, failed and superseded runs, literature-search rationale, the current
failure diagnosis, and the recommended next experiments.

The main physical systems are:

- periodic `10 x 10` antiferromagnetic Heisenberg, `J1=1, J2=0`;
- periodic frustrated square J1-J2, `J1=1, J2=0.5`.

The normalized autoregressive wavefunction is

```text
P(s) = product_t P(s_t | s_<t)
log psi(s) = 0.5 log P(s) + i Phi(s)
```

This archive evaluates total energy together with probability support,
Hamiltonian-connected amplitude ratios, phase/sign coherence, and diagonal and
off-diagonal energy. A low isolated training row is not treated as proof of a
correct state.

## Current conclusion

No new final model has been validated. The strongest direct diagnosis is that
the main SineGRU family enters **conditional-support collapse**:

1. autoregressive conditionals become nearly deterministic;
2. samples concentrate on a few Neel-like configurations;
3. connected spin-flipped configurations receive tiny amplitude ratios;
4. the negative off-diagonal energy nearly disappears;
5. on-policy VMC then has little information about configurations absent from
   the sampled support.

The clearest diagnosed SineGRU checkpoint has:

```text
fresh E/N                  = -0.499199 +/- 0.000091
exact-Neel sample fraction = 95.85%
unique sample fraction     = 1%
off-diagonal E/N           = -0.000044
```

This does not show that KANs are intrinsically unsuitable for NQS. A matched
MLP and a Morlet WavKAN replacement inside the same SineGRU topology also
collapse. A KAN branch performs much better in a different one-chain TKAN
placement, and candidate-only WavKAN substitutions improve early optimization
inside the successful Moss recurrence.

The evidence instead points to interacting effects from nonlinear-map
placement, recurrent state routing, initialization compatibility, probability-
support dynamics, trainer/runtime differences, and phase/sign learning.

The recommended next model is a **Moss-first candidate-only nonlinear
correction** that leaves the original Moss update, carry, heads, spatial state
routing, and paired initialization unchanged.

## Architecture relationships

```text
Corrected TKAN sequence layer
└── OneDSnakeTKAN autoregressive NQS
    ├── seven spline/SineKAN options
    ├── Option-05 spatial-context lineage
    └── EKAN / global-spin-flip Z2 studies

Moss square-lattice MDPeriodic baseline
├── SineGRU
│   ├── factor-isolation sequence
│   ├── matched MLP replacement
│   ├── WavGRU replacement
│   ├── MOD / SR / MinSR / spatial-q tests
│   └── hidden, width, residual, and objective diagnostics
├── standard/direct/reset-GRU diagnostics
├── initialization-package and reset factorials
├── candidate/update/carry WavKAN substitutions
└── Moss-carry TKAN hybrid

Moss-derived H128 line
└── parityAffect features and coupling-conditioned J1-J2 PINN
```

TKAN is LSTM-inspired, but this archive contains no ordinary `LSTM` or
`LSTMCell` model. Moss and SineGRU are custom GRU-like cells without a separate
LSTM cell state. SineGRU is not TKAN merely because it contains SineKAN
branches.

## How to find a model on GitHub

The private repository is intended to be
`CyanTurquoise/TKAN-NQS-Research`. In GitHub, press `t` to open the file finder
and paste an exact path from the table below. A direct URL has the form:

```text
https://github.com/CyanTurquoise/TKAN-NQS-Research/blob/main/<path>
```

The viewer must be signed in to a GitHub account that has access to this
private repository.

| Family | Model location | Main result location |
|---|---|---|
| Corrected TKAN layer | [`TKAN/OriginalModel/tkan/tkan.py`](TKAN/OriginalModel/tkan/tkan.py) | [`TKAN/OriginalModel/README.md`](TKAN/OriginalModel/README.md) |
| OneDSnakeTKAN | [`TKAN/TKAN_NQS/OneDSnakeTKAN/model.py`](TKAN/TKAN_NQS/OneDSnakeTKAN/model.py) | [`TKAN/TKAN_NQS/OneDSnakeTKAN/summary.md`](TKAN/TKAN_NQS/OneDSnakeTKAN/summary.md) |
| Seven TKAN options | [`TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py`](TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/model.py) | [`analysis-report.md`](TKAN/TKAN_NQS/SineKAN_Options_01_to_07_L10_H128_S100_T200_Seed101/analysis-output/analysis-report.md) |
| Option-05 lineage | Search `TKAN/TKAN_NQS/Option05_*`; the lowest completed T10 child is [`forget_bias_model.py`](TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/forget_bias_model.py) | [`52-run analysis`](TKAN/TKAN_NQS/Stage1_BareTKAN_Diagnosis_20260826/analysis-output/analysis-report.md) and [`winning result.json`](TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_forget_bias_init_half_l10_h128_s100_t500_seed101_no_chunk_20260826/result.json) |
| EKAN/Z2 | [`initial model.py`](TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824/model.py) and [`ablation_model.py`](TKAN/TKAN_NQS/Z2EKAN_Ablations_L10_H128_S100_T500_Seeds101_103_20260825/ablation_model.py) | [`initial analysis`](TKAN/TKAN_NQS/EKAN_Z2_Option05_NoChunk_L10_H128_S100_T200_Seeds101_103_20260824/analysis-output/analysis-report.md) and [`failure-aware analysis`](TKAN/TKAN_NQS/Z2EKAN_Ablations_L10_H128_S100_T500_Seeds101_103_20260825/posthoc-failure-aware-analysis/analysis-output/analysis-report.md) |
| Moss square baseline | [`Moss/Square/RNN.py`](Moss/Square/RNN.py) | [`three-seed experiment`](Moss/Square/experiments/OriginalPeriodic_L10_H70_S100_T500_LR5e4_Seeds101_102_103_GPU_20260829/README.md) |
| SineGRU | [`TKAN/SineGRU/model.py`](TKAN/SineGRU/model.py) and [`nqs.py`](TKAN/SineGRU/nqs.py) | [`base analysis`](TKAN/SineGRU/experiments/L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260829/results/l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260829/analysis-output/analysis-report.md) |
| SineGRU factor sequence | [`TKAN/SineGRUFactorSequence/model.py`](TKAN/SineGRUFactorSequence/model.py) | [`analysis-report.md`](TKAN/SineGRUFactorSequence/experiments/L10_H64_S100_T500_LR5e4_Seed101_GPU_20260902/results/sinegru_factor_sequence_l10_seed101_gpu1_20260902/analysis-output/analysis-report.md) |
| Matched SineGRU MLP | [`TKAN/SineGRUMLP/model.py`](TKAN/SineGRUMLP/model.py) | [`analysis-report.md`](TKAN/SineGRUMLP/experiments/FullHeisenberg_L10_H64_MLP24_S100_T500_LR5e4_Seed101_GPU_20260903/results/sinegru_mlp_full_h_l10_h64_mlp24_s100_t500_lr5e4_seed101_gpu1_20260903/analysis-output/analysis-report.md) |
| WavGRU | [`TKAN/WavGRU/model.py`](TKAN/WavGRU/model.py) | [`analysis-report.md`](TKAN/WavGRU/experiments/L10_H64_A4_D8_M3_S100_T500_LR5e4_Seed101_GPU_20260902/results/wavgru_l10_h64_a4_d8_m3_s100_t500_lr5e4_seed101_gpu1_20260902/analysis-output/analysis-report.md) |
| SineGRU support/objective tests | Browse [`TKAN/SineGRU/experiments`](TKAN/SineGRU/experiments) | Start with [`off-diagonal-only`](TKAN/SineGRU/experiments/OffDiagonalOnly_L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260903/results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903/analysis-output/analysis-report.md) and [`Moss-init factorial`](TKAN/SineGRU/experiments/MossInitFactorial_L10_H64_A4_D8_G8_S100_T500_Seed101_20260902/results/sinegru_moss_init_factorial_l10_seed101_gpu1_fullbatch_20260902/analysis-output/analysis-report.md) |
| Moss GRU diagnostics | Browse [`Moss/Square/experiments`](Moss/Square/experiments) | [`reset factorial`](Moss/Square/experiments/MossResetInitFactorial_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_reset_init_factorial_l10_seed101_gpu1_20260902/analysis/analysis-report.md) and [`initialization sequence`](Moss/Square/experiments/MossInitPackageSequence_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_init_package_sequence_l10_seed101_gpu1_20260902/analysis/analysis-report.md) |
| Moss WavKAN substitutions | Each experiment contains `arms/*/source/RNN.py` | [`Heisenberg near-matched analysis`](Moss/Square/experiments/SharedWavKANParameterMatchedSequence_L10_H70_S100_T500_LR5e4_Seed101_GPU_20260903/results/moss_shared_wavkan_parameter_matched_l10_h70_seed101_gpu1_20260903/analysis/analysis-report.md) and [`J1-J2 multi-seed analysis`](Moss/Square/experiments/SharedWavKANJ1J2MultiSeed_L10_H70_J2p5_S100_OriginalT2000_WavT500_LR5e4_Seeds1584_3353_5808_GPU_20260904/results/moss_shared_wavkan_j1j2_multiseed_20260904/analysis/analysis-report.md) |
| Moss-carry TKAN | [`TKAN/MossCarryTKANSequence/model.py`](TKAN/MossCarryTKANSequence/model.py) | [`analysis-report.md`](TKAN/MossCarryTKANSequence/experiments/L10_H64_K5_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260903/results/moss_carry_tkan_sequence_l10_h64_seed101_gpu1_20260903_v2/analysis-output/analysis-report.md) |
| parityAffect/PINN | [`parityAffect/model.py`](parityAffect/model.py) and [`PyTorch PINN model.py`](parityAffect/RNN_PINN_J1J2_PhysicsOnly_PyTorch/model.py) | [`L8 analysis`](parityAffect/RNN_PINN_J1J2_PhysicsOnly_PyTorch/results/l8_1000_comparison/20260812_seed991/analysis-output/analysis-report.md) |
| Reference-only families | [`Moss/Triangular/RNN.py`](Moss/Triangular/RNN.py) and the external sources in [`references/README.md`](references/README.md) | No directly comparable local production result |

## Headline results

- Original Moss H70, unfrustrated Heisenberg: three-seed T10
  `-0.653340 +/- 0.002000 E/N`.
- Best completed Option-05 descendant: T10 `-0.649488`, one training seed and
  no independent fresh evaluation.
- Base SineGRU: fresh `-0.499199 +/- 0.000091`, with direct support-collapse
  evidence.
- Parameter-matched MLP and WavGRU inside SineGRU both remain near `-0.5`.
- Moss reset/initialization factorial: best fresh `-0.654834`; incompatible
  combinations switch abruptly into the `-0.49` basin.
- Shared candidate-WavKAN in Moss, Heisenberg seed 101: T10 `-0.657985`, but
  one seed and roughly 40 times slower.
- Completed J1-J2 three-seed suite: candidate and carry WavKAN are lower than
  Moss at the matched 500-step point in all three seeds, but Moss at 2,000
  steps is lower than their 500-step endpoints. This is an early-optimization
  result, not a converged-state win.
- Full global-spin-flip Z2 projection generally worsens short-budget results.
- Exact MOD restores SineGRU support in one seed but is unstable and worsens
  several other model families under unchanged Adam settings.

## How to read an experiment directory

Use this order:

1. `README.md` for the scientific question and arm definitions.
2. `protocol.py`, `protocol.json`, or `EXPERIMENT_CONTRACT.md` for the locked
   lattice, seed, samples, optimizer, and comparison contract.
3. `model.py`, `source/`, or `arms/*/source/` for the exact implementation.
4. `results/<run>/<arm>/result.json` for the endpoint summary.
5. `results/<run>/<arm>/training.csv` for the full trajectory.
6. `analysis/analysis-report.md` or `analysis-output/analysis-report.md` for the
   validated interpretation.
7. Tests and source hashes for implementation-contract evidence.

Do not infer performance from a folder name or plot alone.

## Evidence rules

- `T10` is a mean over correlated optimizer rows, not ten independent runs.
- A fresh-evaluation Monte Carlo error describes one fixed checkpoint; it is
  not training-seed uncertainty.
- Most experiments have one training seed and are mechanism screens.
- A best training row is not a final variational energy.
- `complete`, `partial`, `failed`, `smoke`, `implemented/unrun`, and `proposed`
  are different statuses.
- Avoiding exact Neel samples is not sufficient; inspect total, diagonal, and
  off-diagonal energies together with support and phase.
- The live `TKAN/OriginalModel/tkan/tkan.py` contains a batch-layout correction
  and is not byte-identical upstream TKAN. Its older provenance text is stale.
- Some historical READMEs say work is unstarted even though later results
  exist. The dated handoff and authoritative analysis reports take precedence.

## Literature searches

Four search bundles explain why each paper family was collected:

| Bundle | Research reason | Main outcome |
|---|---|---|
| [`20260830_sinegru-network-support`](paper-search-results/20260830_sinegru-network-support/summary.md) | Find published evidence for wrong-state remedies, initialization, placement, symmetry, and grid changes | Direct evidence is limited; most local remedies remain hypotheses |
| [`ar_kan_symmetry_standard_20260816_182351`](paper-search-results/ar_kan_symmetry_standard_20260816_182351/summary.md) | Find normalized autoregressive KANs with exact physical symmetry | No searched paper combined normalized AR factorization, KAN conditionals, and exact nontrivial physical symmetry |
| [`kan_autoregressive_recurrent_standard_20260903`](paper-search-results/kan_autoregressive_recurrent_standard_20260903/summary.md) | Distinguish TKAN, KARN, KAGRN, KAN-GRU, KAN-MADE, and serial heads by equations | No verified classical recurrent-KAN AR-NQS/VMC precedent was found |
| [`kan_nqs_suboptimal_trapping_standard_20260830`](paper-search-results/kan_nqs_suboptimal_trapping_standard_20260830/summary.md) | Test whether KANs or NQSs are known to prefer suboptimal states resembling the observed collapse | Trapping is conditional; no universal “KAN prefers Neel” result was found |

Each folder also includes its query plan, screening tables, bibliography
exports, and PRISMA-style log. These are structured scoping searches, not
exhaustive systematic reviews; several discovery-curve fits failed.

## Recommended reading order

1. [Full handoff](GPT_PRO_PROJECT_HANDOFF_2026-09-05.md).
2. [Corrected TKAN](TKAN/OriginalModel/tkan/tkan.py).
3. [Moss square recurrence](Moss/Square/RNN.py).
4. [SineGRU cell](TKAN/SineGRU/model.py) and [NQS wrapper](TKAN/SineGRU/nqs.py).
5. [Option-05 screen](TKAN/TKAN_NQS/Stage1_BareTKAN_Diagnosis_20260826/analysis-output/analysis-report.md).
6. [SineGRU off-diagonal-only analysis](TKAN/SineGRU/experiments/OffDiagonalOnly_L10_H64_A4_D8_G8_S100_T500_LR5e4_Seed101_GPU_20260903/results/offdiagonal_only_l10_h64_a4_d8_g8_s100_t500_lr5e4_seed101_gpu1_20260903/analysis-output/analysis-report.md).
7. [Moss reset factorial](Moss/Square/experiments/MossResetInitFactorial_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_reset_init_factorial_l10_seed101_gpu1_20260902/analysis/analysis-report.md).
8. [Moss initialization sequence](Moss/Square/experiments/MossInitPackageSequence_L10_S100_T500_LR5e4_Seed101_GPU_20260902/results/moss_init_package_sequence_l10_seed101_gpu1_20260902/analysis/analysis-report.md).
9. [Near-matched Moss WavKAN](Moss/Square/experiments/SharedWavKANParameterMatchedSequence_L10_H70_S100_T500_LR5e4_Seed101_GPU_20260903/results/moss_shared_wavkan_parameter_matched_l10_h70_seed101_gpu1_20260903/analysis/analysis-report.md).
10. [J1-J2 multi-seed analysis](Moss/Square/experiments/SharedWavKANJ1J2MultiSeed_L10_H70_J2p5_S100_OriginalT2000_WavT500_LR5e4_Seeds1584_3353_5808_GPU_20260904/results/moss_shared_wavkan_j1j2_multiseed_20260904/analysis/analysis-report.md).
11. The four literature-search summaries and query plans.

## Privacy and access

This curated repository intentionally excludes local environments, nested Git
metadata, raw checkpoints, large numerical arrays, raw logs, generated figures,
and paper PDFs. It is a source-and-compact-results archive, not a complete byte-
for-byte backup of the working folder.

See [PRIVACY_AND_SCOPE.md](PRIVACY_AND_SCOPE.md) and
[ATTRIBUTION.md](ATTRIBUTION.md) before redistributing or changing visibility.
[`PUBLISH_MANIFEST.csv`](PUBLISH_MANIFEST.csv) lists every retained file with
its artifact type, byte size, and SHA-256 checksum.

A private GitHub URL does not automatically give GPT Pro access. GPT Pro must
use a GitHub connection authorized for this repository, or receive a sanitized
export together with this README and the full handoff.
