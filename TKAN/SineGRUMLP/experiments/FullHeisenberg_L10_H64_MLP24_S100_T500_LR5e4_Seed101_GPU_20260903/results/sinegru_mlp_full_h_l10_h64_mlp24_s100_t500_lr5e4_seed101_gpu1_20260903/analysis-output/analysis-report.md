# Parameter-matched MLP versus SineKAN SineGRU

## Answer

Under the locked seed-101 protocol, replacing only the five SineKAN transforms
with parameter-matched MLPs produced the fresh results below.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SineKAN control | -0.49939790 | -0.49919936 +/- 0.00009142 | -0.49915501 | -0.00004437 | 0.9585 | 0.0100 | 0.000616911 | 0.470403 |
| Matched MLP | -0.49928214 | -0.49908516 +/- 0.00016639 | -0.49826002 | -0.00082512 | 0.9165 | 0.0105 | 0.00105987 | 0.125660 |

The MLP replacement does not escape the classical basin. It reaches `E/N<-0.49`
at step 98 rather than step 75 for SineKAN, but both final checkpoints have
approximately 1% unique sampled support and negligible off-diagonal energy.
Therefore SineKAN is not necessary for the collapse; in this seed it accelerates
the route into a failure that the matched MLP also reaches.

## Exact differences

- Fresh total-energy delta (MLP minus SineKAN): +0.00011420 E/N.
- Fresh diagonal-energy delta: +0.00089499 E/N.
- Fresh off-diagonal-energy delta: -0.00078075 E/N.
- Exact-Neel fraction delta: -0.0420.
- Unique-sample fraction delta: +0.0005.

The fresh total-energy difference is only 0.60 combined fixed-checkpoint Monte
Carlo SE and is not resolved at that sampling precision. The MLP off-diagonal
mean is more negative by 0.00078075/site (5.55 combined component-MC SE), but it
remains physically negligible compared with the approximately -0.5/site
off-diagonal contribution of successful Moss-like checkpoints.

## Support interpretation

The lower exact-Neel fraction does not represent broad support. The MLP has only
21 unique configurations in 2,000 samples versus 20 for SineKAN. Its largest
configuration fraction decreases from 0.7565 to 0.48 and collision effective
support rises only from 1.63 to 2.37 configurations. It mainly redistributes
probability among a tiny classical support set.

The MLP mean connected ratio is 1.72x larger, but its median is approximately
`2.09e-10`, versus `7.72e-7` for SineKAN. This highly skewed ratio distribution
and positive mean phase cosine `0.126` do not constitute coherent connected-state
learning.

## Initialization contract

All 14 shared tensor
groups are bitwise paired. Every MLP and SineKAN branch has exactly 296
trainables. On the locked fixed branch-input probe, initial MLP output RMS is
0.505603 versus
0.780756 for SineKAN; no
rescaling or tuning was applied.

## Claim candidate

- Claim: Under this one-seed finite-budget protocol, the parameter-matched MLP
  replacement changed the energy and support diagnostics by the exact values
  above.
  - Source evidence: two complete 500-step trajectories and independent
    2,000-sample full-Hamiltonian checkpoint evaluations.
  - Allowed wording: descriptive seed-101 comparison of the branch basis family.
  - Forbidden stronger wording: statistically significant superiority,
    seed-robust avoidance of collapse, or proof that SineKAN alone causes it.
  - Uncertainty: one independent training seed; MLP and SineKAN initial branch
    output RMS differ despite exact trainable-parameter and shared-tensor pairing.
  - Next check: paired multi-seed replication of the decision-changing outcome.
  - Decision: keep as a controlled one-seed architecture diagnostic.

## Evidence boundary

The 2,000 evaluation samples quantify fixed-checkpoint Monte Carlo uncertainty,
not training-seed uncertainty. Training rows are correlated optimizer states.
No p-value or between-seed confidence interval is valid.
