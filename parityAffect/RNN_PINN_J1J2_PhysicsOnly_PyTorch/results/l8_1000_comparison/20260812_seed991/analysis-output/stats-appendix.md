# Statistical appendix

## Design and unit of analysis

- Methods: unchanged parityAffect baseline and coupling-conditioned PyTorch PINN.
- Primary metric: final energy/site at `g=0`; lower is better.
- Training replications: one seed (991) per method.
- Evaluation sampling: 10,000 autoregressive configurations per reported condition.

## Valid descriptive quantities

- Baseline: `-0.6190492696 ± 0.0004162552` Monte Carlo SE.
- PINN g=0: `-0.4588114619 ± 0.0005492592` Monte Carlo SE.
- Difference: `0.1602378077` energy/site.
- Sampling-only normal interval for difference: `[0.1588870363, 0.1615885791]`.

## Inferential blocker

Normality tests, paired tests, p-values, and seed-level effect sizes are not
defined for one trained seed per method. Training-curve steps are correlated
optimization states and are not treated as independent replications. Evaluation
samples quantify local-energy Monte Carlo error conditional on one trained
wavefunction; they do not repair the missing seed replication.

## Multiple comparisons

There is one predeclared direct contrast, PINN `g=0` versus baseline `g=0`, so
no multiplicity correction is applicable. PINN `g=0.5` is descriptive only.
