# One-branch TKAN_NQS: native KAN versus matched MLP

## Answer

Under the locked seed-101 full-Heisenberg protocol, the exactly parameter-
matched branch replacement produced the fresh results below.

| Arm | Last-10 train E/N | Fresh E/N +/- MC SE | Diagonal E/N | Off-diagonal E/N | Exact Neel | Unique | Connected ratio | Phase cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Native KAN | -0.54481971 | -0.54814136 +/- 0.00088775 | -0.39320502 | -0.15493634 | 0.0170 | 0.9625 | 0.189184 | -0.321437 |
| Matched MLP | -0.11830136 | -0.11830781 +/- 0.00105000 | -0.06752001 | -0.05078781 | 0.0000 | 1.0000 | 0.722801 | -0.101007 |

Native KAN crosses zero energy at step 118 and the classical -0.5 reference at
step 456. The MLP crosses zero at step 203 and never reaches -0.5. Its best row
occurs at step 496, so the fixed budget does not establish MLP convergence.

## Exact differences

- Fresh total-energy delta (MLP minus KAN): +0.42983355 E/N.
- Fresh diagonal-energy delta: +0.32568501 E/N.
- Fresh off-diagonal-energy delta: +0.10414853 E/N.
- Exact-Neel fraction delta: -0.0170.
- Unique-sample fraction delta: +0.0375.

The fresh total-energy difference is 312.6 combined fixed-checkpoint Monte
Carlo SE, so it is unambiguous for these two trained checkpoints. It remains a
one-training-seed result and cannot establish a seed-robust architecture effect.

## Mechanistic interpretation

This result is not explained by classical support collapse. KAN retains 96.25%
unique samples and MLP retains 100%; exact-Neel fractions are only 1.7% and 0%.
The branch substitution instead changes how quickly the output-gated recurrent
state develops structured diagonal correlations and coherent connected phases.

Native KAN learns an opposite-neighbour fraction of approximately 0.893 and a
fresh diagonal contribution of -0.3932/site. MLP remains close to a weakly
correlated distribution, with opposite-neighbour fraction approximately 0.568
and diagonal contribution -0.0675/site.

MLP actually has larger connected-amplitude ratios (mean 0.723, median 0.635)
than KAN (mean 0.189, median 0.057), but its phase cosine is less favorable.
Using `E_off/N = p_opposite * mean(Re ratio)`, the derived amplitude-weighted
phase cosine is -0.917 for KAN versus -0.124 for MLP. KAN therefore places its
large connected amplitudes much more selectively on correctly phased spin
flips, yielding three times more negative off-diagonal energy.

The comparison is between the released `KANLinear(..., use_layernorm=True)`
package and a traditional MLP. It does not isolate the spline basis from KAN's
internal layer normalization. Trainable counts match exactly, but KAN also has
20 fixed grid values while MLP has none.

## Initialization contract

All 12 shared
tensor groups are bitwise paired, and both nonlinear branches have exactly 34
trainables. On the fixed branch-input probe, initial MLP output RMS is
0.910197 versus
0.708957 for KAN;
no rescaling or tuning was applied.

## Claim candidate

- Claim: Under this one-seed finite-budget protocol, changing only the nonlinear
  branch family produced the exact energy/support differences above.
  - Source evidence: two complete 500-step trajectories and independent
    2,000-sample full-Hamiltonian checkpoint evaluations.
  - Allowed wording: descriptive seed-101 KAN-versus-MLP branch comparison.
  - Forbidden stronger wording: statistically significant superiority,
    seed-robust behavior, or a general conclusion about KAN versus MLP.
  - Uncertainty: one independent seed and unmatched initial branch-output RMS.
  - Next check: replicate both paired arms across training seeds.
  - Decision: keep as a controlled one-seed architecture diagnostic.

## Evidence boundary

The 2,000 samples quantify fixed-checkpoint Monte Carlo uncertainty, not
training-seed uncertainty. The 500 rows are correlated optimizer states, so no
p-value or between-seed confidence interval is valid.
