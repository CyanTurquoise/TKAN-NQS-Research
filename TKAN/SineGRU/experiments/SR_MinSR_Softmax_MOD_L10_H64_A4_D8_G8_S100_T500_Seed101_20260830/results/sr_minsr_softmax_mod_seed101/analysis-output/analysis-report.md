# SR and MinSR replacement comparison

## Analysis question

Under the matched L10, H64, A4, D8, G8, 100-sample, 500-step,
learning-rate-5e-4, seed-101, no-Marshall/U1/C4v/parity protocol, how do
matrix-free SR and sample-space MinSR change the softmax and square-modulus
SineGRU energy trajectories and compute cost relative to Adam?

The initial concurrent softmax-SR process received SIGTERM after 40 finite rows
and produced no checkpoint. It is preserved under
`softmax_sr_failed_sigterm_step40/`, excluded here, and replaced by the
completed standalone rerun from the same seed and sources.

| Model | Params | Final E/N | Best E/N | Last-10 E/N | Diagnostic E/N | Offdiag E/N | Ratio | Phase RMS | Néel | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Softmax + Adam | 56,540 | -0.500018349 | -0.516617661 | -0.499721729 | -0.498435199 | -0.000235207 | 4.453e-04 | 1.505 | 0.910 | 157.967 |
| Softmax + SR | 56,540 | -0.152925501 | -0.162972202 | -0.153462097 | -0.155975550 | 0.020924456 | 5.672e-01 | 1.841 | 0.000 | 361.219 |
| Softmax + MinSR | 56,540 | -0.153391171 | -0.162407055 | -0.153715263 | -0.159683868 | 0.017916141 | 5.635e-01 | 1.840 | 0.000 | 313.521 |
| Modulus + Adam | 56,540 | -0.572358360 | -0.584773712 | -0.574994102 | -0.575415432 | -0.177215397 | 2.044e-01 | 0.294 | 0.010 | 162.974 |
| Modulus + SR | 56,540 | -0.077441587 | -0.084637480 | -0.070052277 | -0.073298752 | 0.003601247 | 8.250e-02 | 1.932 | 0.000 | 356.605 |
| Modulus + MinSR | 56,540 | -0.074919114 | -0.085483084 | -0.069509229 | -0.080666885 | -0.003366887 | 9.566e-02 | 1.934 | 0.000 | 314.426 |

SR and MinSR use the same real-parameter complex-wavefunction metric, learning
rate, and damping. MinSR is the sample-space reformulation of the same damped
normal equation; any trajectory difference is numerical/stochastic, not added
model capacity.

## Claim candidates

- Claim: The natural-gradient replacements changed the one-seed finite-budget
  endpoint and runtime relative to the matched Adam controls.
  - Source evidence: complete 500-row curves, solver diagnostics, timing, and
    post-checkpoint mechanism diagnostics.
  - Allowed wording: descriptive result for this fixed learning-rate/damping
    configuration.
  - Forbidden stronger wording: optimally tuned SR/MinSR performance or
    architecture-level superiority.
  - Uncertainty: one seed; the SR learning rate was deliberately inherited from
    Adam rather than tuned independently.
  - Decision: retain only as a replacement-only diagnostic.
