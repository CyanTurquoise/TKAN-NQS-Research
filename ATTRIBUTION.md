# Attribution and licensing boundaries

This archive contains a mixture of upstream research code, corrected or derived
implementations, and local experiments. Private repository visibility does not
remove upstream licensing or attribution obligations.

## TKAN

- Paper: Genet and Inzirillo, *TKAN: Temporal Kolmogorov-Arnold Networks*,
  arXiv:2405.07344.
- Upstream repository: <https://github.com/remigenet/TKAN>
- The preserved upstream licence is
  [`TKAN/OriginalModel/LICENCE`](TKAN/OriginalModel/LICENCE), CC BY-NC-SA 4.0.
- The live `TKAN/OriginalModel/tkan/tkan.py` in this archive contains the later
  batch-major multi-branch correction and must be described as a corrected
  derivative, not as byte-identical upstream source. The older local provenance
  sentence claiming byte identity is stale and is retained only as an audit
  warning.

## Moss / HeisenbergRNN

- Paper/repository line: <https://github.com/mschuylermoss/HeisenbergRNN>
- The local source snapshot and its experiment overlays are retained because
  they are essential to interpreting the private research results.
- No licence file was found in the inspected local Moss checkout. Do not make
  these copies public, sublicense them, or assume redistribution rights without
  permission or a fresh upstream licence review.
- Experiment `source/` and `arms/*/source/` folders may contain exact or modified
  Moss-derived snapshots. Their `result.json`, protocol, and source-hash records
  identify the executed copy.

## SineKAN NQS

- Paper: arXiv:2506.01891, <https://arxiv.org/abs/2506.01891>
- Paper-linked code referenced by the local literature audit:
  <https://github.com/ereinha/SineKAN_NQS>
- The paper PDF is not redistributed in this archive.

## AR-KAN

- Paper: arXiv:2509.02967, <https://arxiv.org/abs/2509.02967>
- Official repository: <https://github.com/ChenZeng001/AR-KAN>
- The dirty local checkout and its environment are not copied here; use the
  official repository.

## Local research material

The Option-05, SineGRU, WavGRU, Moss-carry, WavKAN placement, EKAN/Z2, and PINN
folders contain local derivatives and experiment artifacts. No blanket licence
is granted by this archive. Preserve source-specific notices and consult the
owner before redistribution.
