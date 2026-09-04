# Literature rationale: gatewise ordinary-upper-hidden deltas

## Exact intervention

The completed half-bias winner sends the sum of the snake-chain hidden state
and the ordinary causal upper hidden state through one packed recurrent kernel.
Writing that kernel as `R = [R_i, R_f, R_c]`, this arm adds only

```text
delta_i * h_upper R_i
delta_f * h_upper R_f
delta_c * h_upper R_c
```

to the raw input, forget, and candidate preactivations. The three deltas start
at zero, so the initial wavefunction is exactly the 0.12 probability-init,
+0.5 forget-bias parent. The KAN output gate, candidate coupling, cell-write
path, five branch states, all spin and periodic paths, heads, Hamiltonian, and
optimizer are unchanged.

## Primary literature facts

Hibat-Allah et al., *Recurrent Neural Network Wave Functions*, Appendix B,
Eq. 23, use separate full horizontal and vertical matrices in a two-dimensional
autoregressive RNN-NQS:

- https://arxiv.org/html/2002.02973v4

Moss et al., *Leveraging recurrence in neural network wavefunctions for
large-scale simulations of Heisenberg antiferromagnets on the square lattice*,
Appendix B, concatenate four direction-labelled hidden vectors and spins before
the candidate and update-gate matrices. Zero-initialized not-yet-generated
neighbors preserve autoregressive causality:

- https://arxiv.org/html/2502.17144v3

Graves, Fernandez, and Schmidhuber, *Multi-Dimensional Recurrent Neural
Networks*, describe one recurrent connection per spatial dimension and, for
multidimensional LSTM, one forget gate per predecessor dimension:

- https://arxiv.org/abs/0705.2011

## Evidence boundary

Those papers support direction-specific recurrent processing. None proposes
three scalar multipliers of existing TKAN gate blocks. This arm is therefore a
new capacity-matched TKAN ablation, not a faithful implementation of the Moss,
2D vanilla-RNN, or multidimensional-LSTM cells.

The completed 128-feature vertical scaling, independent rank-1/rank-4 main
vertical maps, and branch-only direction scales do not instantiate this
parameterization. Their regressions lower the prior that another vertical-path
change will close the energy gap, but do not test full-rank `R_g` reuse with an
independent scalar for each main gate.

## Interpretation limit

This is one seed-101 trajectory and its 500 training rows are autocorrelated.
Passing or failing the locked endpoint gate is descriptive evidence for this
run only. It is not an architecture-level statistical claim, and individual
learned deltas must not be assigned causal physical meaning from one run.
