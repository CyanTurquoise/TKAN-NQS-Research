# Stage-1 bare TKAN analysis

## Analysis question

Why did the original bare TKAN variants underperform bare Moss on the periodic 10x10 Heisenberg model, and which isolated changes close the gap under H128, 100 samples, 500 calls, Adam 5e-4, no chunking, and no Marshall/U(1)/C4v/Z2 constraints?

## Evidence status

- Validated matched runs: **52** total; every included run has 500 contiguous finite CSV rows, a `RUN_DONE` log, and a complete checkpoint.
- Unit of analysis: one seed-101 training trajectory per arm. Training rows are autocorrelated, not independent replicates.
- Inferential statistics, confidence intervals, and architecture-level significance claims are blocked because n=1 per arm.
- All endpoint comparisons are descriptive training-batch estimates; no shared independent post-checkpoint evaluation is used for the main gate.

## Key findings

1. Bare Moss reaches last-10 energy/site **-0.65336870**. The original SineKAN parent reaches **-0.57449653**, a gap of **0.07887217**.
2. The best bare TKAN reaches **-0.64907567** with 60,475 parameters, only 131 above Moss. Its remaining gap is **0.00429303**; the isolated program closes **94.6%** of the original last-10 gap but does not pass stage 1.
3. The strongest successful mechanisms are direct causal 2D context, context-aware KAN branches, KAN-to-candidate memory content, direction-specific upper spins, causal vertical periodic closure, and a 0.12x probability-head initialization.
4. Phase capacity is not the principal final bottleneck. The checkpoint diagnostic shows the best TKAN has lower flip-phase error than Moss, while early TKAN variants primarily lose off-diagonal energy through small connected-state amplitude ratios.
5. B-spline collapse is qualitatively distinct: its last-10 entropy proxy is 0.91 nats and its energy stays near the classical Neel value -0.5/site.

## Claim candidates

- Claim:
  - Source evidence: SineKAN parent -0.57449653; best bare TKAN -0.64907567; Moss -0.65336870.
  - Allowed wording: "The tested spatial/KAN-path/initialization changes descriptively close 94.6% of the one-seed last-10 gap to bare Moss."
  - Forbidden stronger wording: "TKAN matches Moss" or "the changes significantly improve TKAN."
  - Uncertainty: one seed, exploratory winner selection, correlated training batches, different TensorFlow runtimes.
  - Next check: replicate the locked winner and Moss on matched seeds with independent checkpoint evaluation.
  - Decision: keep, bounded.

- Claim:
  - Source evidence: checkpoint decomposition in `checkpoint_diagnostics.csv`.
  - Allowed wording: "Early TKAN error is consistent with insufficient off-diagonal amplitude weight; after spatial and initialization fixes, phase error is no worse than Moss in the sampled diagnostic."
  - Forbidden stronger wording: "Phase is solved exactly" or a causal claim from 100 diagnostic samples.
  - Uncertainty: self-sampled, one diagnostic seed, model-specific distributions.
  - Next check: repeat diagnostics with a larger fixed evaluation set.
  - Decision: keep, weakened.

## Decision

Retain `Probability init 0.12x` as the current bare TKAN candidate. Do not retain modulus output, wider A5 branches, extra vertical cell/branch substates, generic phase changes, or extra main-gate spatial maps. Stage 1 remains incomplete because -0.64907567 is above Moss -0.65336870.
