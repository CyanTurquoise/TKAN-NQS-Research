# L=8 parityAffect versus coupling-conditioned PINN

## Analysis question

Does the coupling-conditioned PINN improve or degrade the unchanged
`parityAffect` state at the directly comparable `g=0` Hamiltonian after 1000
optimizer steps and a 10,000-sample final evaluation?

## Primary result

| Method | g | Parameters | Evaluation samples | Energy/site | Monte Carlo SE |
|---|---:|---:|---:|---:|---:|
| parityAffect baseline | 0.0 | 199428 | 10000 | -0.6190492696 | 0.0004162552 |
| PyTorch PINN | 0.0 | 234805 | 10000 | -0.4588114619 | 0.0005492592 |
| PyTorch PINN | 0.5 | 234805 | 10000 | -0.2989993691 | 0.0006092640 |

The directly comparable difference is `PINN(g=0) - baseline = 0.1602378077`
energy/site (+25.8845% relative to the magnitude of the baseline).
The normal-approximation interval from final Monte Carlo sampling error alone is
`[0.1588870363, 0.1615885791]`. This interval does **not** include
training-seed uncertainty.

The real local-energy standard deviation per site was
`0.0416255167` for parityAffect and
`0.0549259189` for PINN `g=0`, so the
PINN state also retained a broader real local-energy distribution.

## PINN residual dynamics

- Stationary variance residual/site: `0.02451277` at step 1
  to `0.23265436` at step 1000
  (`9.49x`).
- Coupling-gradient residual/site: `0.01855387` at step 1
  to `0.16973099` at step 1000
  (`9.15x`).

Both residuals fell from their mid-run peaks but ended well above initialization.
At the chosen weights and 1000-step budget, the auxiliary terms therefore did
not drive their raw diagnostics below the initial state.

## Evidence boundary

- The unit for method-level inference is a trained seed, and there is only one
  seed per method. A p-value, seed-level confidence interval, and standardized
  effect size are therefore invalid and are not reported.
- The 10,000 local-energy samples estimate uncertainty conditional on each
  trained state; they are not 10,000 independent training replications.
- Only PINN `g=0` is Hamiltonian-matched to parityAffect. PINN `g=0.5` is
  reported for stability/coverage, not as a baseline contrast.
- This is an end-to-end comparison: the PINN has 35377
  additional coupling-adapter parameters and sees 50 samples per coupling per
  update, whereas parityAffect sees 100 `g=0` samples.
- The nine shared seed-991 MD-RNN, amplitude-head, and phase-head tensors were
  verified byte-for-byte equal before training.
- The control retains clipped-softmax probabilities and a bounded
  `pi * softsign(phase_head)` output; the PINN uses exact log-softmax
  probabilities and a linear phase head. The outcome therefore cannot be
  attributed to the auxiliary losses alone.

## Claim candidates

- Claim:
  - Source evidence: final 10,000-sample evaluations at seed 991.
  - Allowed wording: At seed 991 and the fixed 1000-step budget, the PINN g=0 evaluation degraded by 0.16023781 energy/site relative to parityAffect.
  - Forbidden stronger wording: "PINN generally degrades parityAffect" or
    any significance/generalization claim.
  - Uncertainty: Monte Carlo SE is quantified; across-seed uncertainty is unknown.
  - Next check: repeat the matched protocol for at least 5 seeds and add an
    energy-only conditioned ablation with the same architecture/sample split,
    plus a parityAffect-compatible bounded-phase ablation.
  - Decision: keep as a finite-budget observation.

## What changed in the experimental understanding

The PyTorch reorganization established that the complete variance-plus-response
PINN objective is computationally feasible at `L=8`, where the TensorFlow graph
could not finish one step. A deterministic fixed-batch validation matched the
TensorFlow loss, condition metrics, and all 18 parameter-gradient tensors within
float32 tolerance. The numeric result above determines whether this end-to-end
PINN version helps at the fixed budget; attribution to the auxiliary physics
terms remains blocked without the energy-only conditioned ablation.
