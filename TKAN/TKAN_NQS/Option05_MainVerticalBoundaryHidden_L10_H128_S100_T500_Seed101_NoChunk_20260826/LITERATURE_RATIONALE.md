# Literature rationale: main vertical-boundary hidden path

Multidimensional recurrent networks use distinct causal predecessor states for
each spatial direction ([Graves et al., arXiv:0705.2011](https://arxiv.org/abs/0705.2011)).
The two-dimensional autoregressive NQS of Hibat-Allah et al.
([arXiv:2002.02973](https://arxiv.org/abs/2002.02973)) likewise routes already
generated horizontal and vertical hidden states into the recurrent update.
Moss et al. ([arXiv:2502.17144](https://arxiv.org/abs/2502.17144)) extend this
construction with causal pseudo-periodic hidden/spin slots.

The retained TKAN already caches the first-row hidden state, but sends it only
through the KAN output-gate branches on the final row. This arm adds that same
causal value to the packed main-gate recurrence through one zero-initialized
scalar and the existing recurrent kernel. It is therefore initially identical
to the 0.12-times winner and adds one parameter. Reusing one scalar/kernel is a
new parameter-matched TKAN transfer hypothesis, not an equation from those
papers.
