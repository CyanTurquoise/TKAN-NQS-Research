# Option 05 versus approximately-60k Moss RNN trend analysis

## Comparison identity

The phrase `H=60 model` is interpreted as the approximately 60k-parameter Moss
control that was actually run: hidden width H70 with 60,344 parameters. No H60
hidden-width artifact exists in the workspace. Option 05 has H128 but 57,828
parameters because its recurrence is factorized through five A4/D8 Sine branches.

The runs match on periodic L10, seed 101, 100 samples/update, 200 rows, Adam
learning rate 5e-4, complex phase learning, and no Marshall/U(1)/C4v constraint.
They differ in model structure, TensorFlow/Keras runtime, and local-energy
batching. A fixed-sample check found the two Hamiltonian evaluators agree to
`9.537e-07`, so normalization is
not a credible explanation for the trend difference.

## Numeric comparison

| Metric | Option 05 wide Sine | Moss H70 |
|---|---:|---:|
| Parameters | 57,828 | 60,344 |
| First E/site | 0.49147282 | 0.47646984 |
| Final E/site | -0.58182076 | -0.57820473 |
| Best E/site | -0.58182076 | -0.57957153 |
| Last-10 mean E/site | -0.56447290 | -0.57434153 |
| First step <= -0.5 | 97 | 143 |
| First step <= -0.55 | 107 | 167 |
| Last-20 mean log P(s) | -38.0068 | -64.0284 |
| Last-20 local-energy SD/site | 0.053125 | 0.035489 |
| Training seconds | 2964.307 | 28.858 |

## Evidence-backed interpretation

1. The trajectories are strongly related (`r=0.9738`)
   and finish in nearly the same basin. Option 05 reaches -0.55 at step
   107, then largely plateaus;
   Moss reaches it at step 167 but
   continues improving through the final window.
2. Option 05 concentrates its sampled distribution much more strongly: its
   last-20 mean log P(s) moves to
   -38.01, versus
   -64.03 for Moss. Since on-policy
   mean log P estimates negative configuration entropy, this supports rapid
   basin capture followed by reduced exploration.
3. Option 05 also retains higher late local-energy variability
   (0.05313 versus
   0.03549 per site). This
   makes its favorable row-200 endpoint less representative than its last-10
   mean; Moss has the better last-10 mean by
   0.00987/site.
4. The most plausible structural cause is the recurrence: Option 05 uses a
   one-dimensional snake TKAN whose five trainable-frequency Sine branches gate
   a positive sigmoid candidate/cell update. Moss uses a signed tanh candidate
   and direct four-neighbour 2D state mixing. The former can switch rapidly when
   the Sine output gate aligns, while the latter supports smoother continued
   spatial refinement.
5. This is not causally isolated. Seed 101 produces different initial tensors
   and Monte Carlo streams across the two architectures and TensorFlow runtimes.
   Option 05 uses 50 sample chunks of two; Moss uses one vectorized call. Those
   paths are mathematically equivalent but differ in floating-point order and
   execution runtime.

## Claim candidate

- Claim:
  - Source evidence: two complete 200-row curves, protocols, checkpoints, and the fixed-sample Hamiltonian check.
  - Allowed wording: In seed 101, Option 05 entered its low-energy basin earlier and then plateaued, while the approximately-60k Moss H70 model improved more gradually and had the lower last-10 mean.
  - Forbidden stronger wording: SineKAN intrinsically converges faster, or Moss is generally more stable.
  - Uncertainty: one seed, different initialization/runtime, no post-checkpoint evaluation, and no gate/gradient diagnostic logs.
  - Next check: run seeds 101, 202, and 303 using one shared trainer/evaluator and log entropy, gate means, gradient norm, and local-energy variance.
  - Decision: keep as a mechanistic hypothesis and finite-budget observation, not a causal conclusion.
