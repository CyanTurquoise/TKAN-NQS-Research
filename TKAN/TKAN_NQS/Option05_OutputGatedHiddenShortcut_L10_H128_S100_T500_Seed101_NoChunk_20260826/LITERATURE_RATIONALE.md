# Literature and evidence boundary: output-gated hidden shortcut

The local Moss `MDPeriodic` cell directly mixes a nonlinear candidate with a
learned linear carry of four direction-labelled neighbor states:

```text
new_state = u * candidate + (1-u) * concat(states) @ Wmerge
```

The half-bias TKAN winner instead ends with
`hidden = output_gate * tanh(cell_state)`. The 61 completed matched Option-5
arms cover spatial inputs, main gates, candidate and cell writes, periodic
paths, readout paths, and initialization, but none adds a final causal-hidden
shortcut. The current parent reaches last-10 `-0.649488410949707`, versus Moss
`-0.6533686981201171`.

The original TKAN paper defines the output as
`h_t = o_t * tanh(c_t)` while deriving `o_t` from RKAN outputs
([arXiv:2405.07344v4](https://arxiv.org/html/2405.07344v4)). Residual LSTM adds
a matched-dimension shortcut inside the existing LSTM output gate while leaving
the cell update unchanged
([arXiv:1701.03360v3](https://arxiv.org/pdf/1701.03360v3)). ReZero supports a
single zero-initialized scalar for introducing a residual branch without
changing the initial function
([arXiv:2003.04887](https://arxiv.org/abs/2003.04887)).

These are transfer arguments only. Residual LSTM studies shortcuts between
stacked speech-model layers, ReZero studies deep feed-forward and Transformer
blocks, and the TKAN paper studies time-series forecasting. None tests the
present causal lattice-neighbor shortcut, variational Monte Carlo, or a
Heisenberg NQS. This is one final structural arm, not authorization for gamma
initialization or width sweeps. Failure closes this shortcut family.
