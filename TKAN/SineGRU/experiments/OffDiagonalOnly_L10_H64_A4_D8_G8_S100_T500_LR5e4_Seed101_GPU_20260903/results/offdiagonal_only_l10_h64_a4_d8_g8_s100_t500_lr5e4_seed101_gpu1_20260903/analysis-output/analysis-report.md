# SineGRU off-diagonal-only diagnostic

## Answer

The off-diagonal-only arm provides positive but limited one-seed evidence that SineGRU can discover and optimize the connected exchange term when the diagonal shortcut is removed.

| Arm | Fresh full E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full-H training control | -0.49919936 +/- 0.00009142 | -0.49915501 | -0.00004437 | 0.9585 | 0.0100 | 0.000616911 | 0.470403 |
| Off-diagonal-only training | -0.12500903 +/- 0.00126077 | -0.10059001 | -0.02441903 | 0.0000 | 1.0000 | 0.683046 | -0.058020 |

## Exact changes

- Fresh off-diagonal energy delta (off-diagonal-only minus control): -0.02437466 E/N.
- Fresh diagonal energy delta: +0.39856501 E/N.
- Fresh full-Heisenberg energy delta: +0.37419033 E/N.
- Connected-ratio factor: 1107.203x.
- Exact-Neel fraction delta: -0.9585.
- Unique-sample fraction delta: +0.9900.

## Mechanistic interpretation

Removing the diagonal reward prevents the softmax support collapse seen in the
full-H control: all 2,000 fresh samples are unique, no exact Neel configuration
is sampled, and mean conditional entropy is 0.5703 rather than 0.00766 nats per
site. The connected-amplitude ratio rises by 1,107x, so the model clearly
exposes Hamiltonian-connected configurations to the objective.

The learned phase relation remains weak. Its connected phase cosine is only
-0.0580, far from the ideal -1, and the resulting off-diagonal energy is only
-0.02442/site. For context, the earlier same-core MOD checkpoint reached phase
cosine -0.961 and off-diagonal energy -0.1772/site. The new result therefore
localizes the remaining weakness more toward coherent phase/sign organization
than toward absence of connected amplitude support.

The full-Heisenberg energy is much worse because the diagonal term is not
optimized. The best sampled off-diagonal row occurs at the final step, so this
500-update run also does not establish that the off-diagonal objective has
converged.

## Claim candidate

- Claim: The off-diagonal-only arm provides positive but limited one-seed evidence that SineGRU can discover and optimize the connected exchange term when the diagonal shortcut is removed.
  - Source evidence: complete 500-step curves and independent 2,000-sample full-Hamiltonian evaluations of both fixed checkpoints.
  - Allowed wording: descriptive seed-101 evidence about this minimum-delta objective intervention.
  - Forbidden stronger wording: proof of a seed-robust mechanism, a better Heisenberg ground state, or a general off-diagonal pretraining remedy.
  - Uncertainty: one independently trained seed per objective; evaluation samples measure fixed-checkpoint Monte Carlo uncertainty only.
  - Next check: replicate paired training seeds before a causal or general claim.
  - Decision: keep as a bounded mechanism diagnostic.

## Evidence boundary

The off-diagonal-only arm optimizes a different Hamiltonian. Its full-Heisenberg
energy is evaluation-only and does not enter the training gradient. The 500
training rows are correlated optimizer states rather than independent samples.
