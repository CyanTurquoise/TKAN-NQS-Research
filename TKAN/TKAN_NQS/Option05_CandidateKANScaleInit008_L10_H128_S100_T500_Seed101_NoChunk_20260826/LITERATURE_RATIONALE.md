# Literature rationale: candidate-KAN scalar warm start

The live half-forget-bias winner contains two trainable scalar routes that begin
at zero. The candidate route is

`candidate = sigmoid(candidate_logit + alpha * kan_logit)`,

while the independent signed cell-write route adds

`beta * input_gate * tanh(kan_logit)`

to the cell state. Restoring the half-forget-bias winner checkpoint gives
`alpha=0.071462176740` and `beta=0.106091894209`. Independent successful
ancestors place alpha near the same value: 0.077868 for the first candidate arm,
0.080751 after upper-spin branches, and 0.077147--0.077761 in the strongest
periodic descendants. The first candidate route produced a much larger isolated
endpoint gain than the later cell-write route. This motivates a single rounded
warm start `alpha=0.08`, while beta remains exactly zero and the winning
forget-gate bias remains exactly 0.5 at initialization.

Three verified primary references delimit the transfer:

- Bachlechner et al., *ReZero is All You Need: Fast Convergence at Large
  Depth*, [arXiv:2003.04887](https://arxiv.org/abs/2003.04887), show that a
  zero-initialized learned residual scalar preserves an initial identity map and
  accelerates very deep feed-forward networks. Their result supports the
  existing zero-start design, not copying a trained endpoint.
- Touvron et al., *Going deeper with Image Transformers*,
  [doi:10.1109/ICCV48922.2021.00010](https://doi.org/10.1109/ICCV48922.2021.00010),
  introduce LayerScale and find that a small nonzero constant can outperform
  zero initialization. Their values depend strongly on transformer depth and
  their gates are per channel, not recurrent TKAN scalars.
- Kusupati et al., *FastGRNN*,
  [arXiv:1901.02358](https://arxiv.org/abs/1901.02358), analyze recurrent
  scalar state mixing. Their learned update coefficient scales as `O(1/T)` and
  is 0.0654 for a 99-step task; they also report a learnable range 0.005--0.08.
  FastRNN mixes the complete recurrent state and does not test warm-starting a
  KAN candidate logit.

No primary NQS study located in the focused search prescribes nonzero residual
scalar initialization. The value 0.08 is therefore a checkpoint-guided,
one-seed TKAN hypothesis. Initializing alpha and beta together would activate two
different equations and would not be a one-factor ablation.
