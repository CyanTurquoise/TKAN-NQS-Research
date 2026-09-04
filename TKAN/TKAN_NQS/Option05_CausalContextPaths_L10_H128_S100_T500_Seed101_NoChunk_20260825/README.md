# Option-5 causal-context path ablations

This copy-on-write experiment separates the only successful structural change,
causal previous-row hidden context, into three one-factor arms:

- `phase_only_vertical_context`: context enters only the phase readout;
- `probability_only_vertical_context`: context enters only the probability
  readout and both sampler/scorer use the same contextual logits;
- `row_turn_corrected_vertical_hidden`: the successful recurrent-context arm is
  unchanged except that the coincident row-turn predecessor is counted once.

Every arm has 57,828 trainable parameters and uses periodic L10, H128, 100
samples/update, 500 Adam updates, constant learning rate 5e-4, seed 101, one
visible GPU, the complete 100-by-200 connected-configuration batch, learned
complex phases, no chunking, and no Marshall/U(1)/C4v/global-spin-flip symmetry.

The original Option-5 and prior vertical-hidden sources are imported unchanged.
See `LITERATURE_RATIONALE.md` for the verified facts and transfer boundaries.
