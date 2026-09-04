# Literature and evidence boundary: signed main-candidate residual

The primary TKAN specification deliberately uses a sigmoid internal candidate,
not a signed tanh candidate: Genet and Inzirillo define
`c_t = f_t c_(t-1) + i_t c_tilde` with `c_tilde = sigmoid(...)`
([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)). The active
TensorFlow Option-5 path retains that convention. This arm is therefore not a
TKAN bug fix.

There is nevertheless a precise recurrent-model motivation for testing signed
candidate content. Classical LSTM introduces a gated, signed squashing function
for new cell content
([doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)).
Hibat-Allah et al. use a tanh candidate in the GRU recurrence of their
autoregressive neural quantum state
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).
The official Moss HeisenbergRNN source likewise uses a tanh candidate in its
four-neighbour GRU-like recurrence. Those models are not TKAN and do not define
the residual below; they support only the narrower hypothesis that signed main
recurrent content may be useful.

The current half-bias parent computes

```text
z = candidate_logit + alpha * kan_logit
candidate = sigmoid(z)
cell = forget_gate * previous_cell + input_gate * candidate
cell += beta * input_gate * tanh(kan_logit)
```

This arm retains every term and adds

```text
cell += eta * input_gate * tanh(z)
```

where `eta` is one zero-initialized scalar. At `eta = 0`, the complete forward
function, ancestral sampling distribution, local-energy ratios, and gradients of
all parent parameters are exactly the parent values. The derivative with respect
to eta is `input_gate * tanh(z)`, so the new route can learn immediately.

This differs from the failed wholesale tanh replacement, which removed the
sigmoid path; from candidate-bias `-0.5`, which changed the initial function but
could not create a signed write; and from the retained beta route, whose signed
content is driven by `kan_logit` rather than the effective main-candidate
preactivation `z`.

No primary LSTM, TKAN, Moss, or recurrent-NQS paper prescribes the parallel
`sigmoid(z) + eta * tanh(z)` update. It is a one-factor, literature-motivated NQS
hypothesis. It is not an interpolation that recovers a standard LSTM at any fixed
eta because the sigmoid term is always retained. Eta is unbounded: the learned
write can become negative or exceed one, and elementwise gradient clipping does
not bound the recurrent state.
