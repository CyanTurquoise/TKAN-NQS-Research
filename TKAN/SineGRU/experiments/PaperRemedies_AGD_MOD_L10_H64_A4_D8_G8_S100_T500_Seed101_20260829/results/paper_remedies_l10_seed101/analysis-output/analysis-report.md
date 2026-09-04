# Paper-remedy comparison for periodic SineGRU

## Analysis question

Under the same L10, H64, A4, D8, G8, 100-sample, 500-step, Adam 5e-4,
seed-101, learned-complex-phase, no-Marshall/U1/C4v/parity protocol, do the
paper-derived AGD and square-modulus interventions avoid the baseline's
configuration collapse and lower ordinary sampled energy per site?

| Model | Final E/N | Best E/N | Last-10 E/N | Last-50 E/N | Diagnostic E/N | Offdiag E/N | Ratio | Néel fraction | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | -0.500018349 | -0.516617661 | -0.499721729 | -0.499458752 | -0.498435199 | -0.000235207 | 4.453e-04 | 0.910 | 157.967 |
| AGD | -0.478234100 | -0.548229752 | -0.489182465 | -0.480280299 | -0.479813606 | -0.003413617 | 2.371e-02 | 0.670 | 160.408 |
| MOD | -0.572358360 | -0.584773712 | -0.574994102 | -0.567359839 | -0.575415432 | -0.177215397 | 2.044e-01 | 0.010 | 162.974 |

AGD's last-10 mean is **not lower** than the baseline by
`+0.010539265/site`. The modulus
arm is **lower** than the baseline by
`-0.075272373/site`.

## Claim candidates

- Claim: AGD changed the one-seed finite-budget endpoint relative to the matched
  baseline.
  - Source evidence: complete 500-row curves, checkpoint diagnostics, and the
    exact numerical delta above.
  - Allowed wording: descriptive result under this derived 100-draw AGD
    adaptation.
  - Forbidden stronger wording: validation or refutation of the AGD paper,
    which used up to 1e12 nominal draws and a much longer schedule.
  - Uncertainty: one seed and exploratory cross-paper adaptation.
  - Decision: keep as a bounded diagnostic.

- Claim: Replacing softmax with square-modulus normalization changed the
  one-seed endpoint relative to baseline.
  - Source evidence: parameter-matched complete curves and diagnostics.
  - Allowed wording: model-specific Adam ablation of the paper's probability map.
  - Forbidden stronger wording: general conclusion about modulus VMC, which the
    paper reports only preliminarily in specific initialization/SR regimes.
  - Uncertainty: one seed and unchanged Glorot initialization.
  - Decision: keep as a bounded diagnostic.
