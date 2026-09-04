# Literature rationale: which path needs causal 2D context?

## Verified facts

The preceding multidimensional-recurrence search verified four primary sources:

1. Graves, Fernandez, and Schmidhuber, *Multi-Dimensional Recurrent Neural
   Networks*, [arXiv:0705.2011](https://arxiv.org/abs/0705.2011), replaces the
   one-dimensional predecessor with causal predecessors along each data
   dimension.
2. van den Oord et al., *Pixel Recurrent Neural Networks*,
   [arXiv:1601.06759](https://arxiv.org/abs/1601.06759), shows that explicit 2D
   context is compatible with normalized autoregressive factorization.
3. Hibat-Allah et al., *Recurrent neural network wave functions*,
   [doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358),
   uses causal horizontal and vertical states/spins in a 2D autoregressive NQS.
4. Moss et al., *Leveraging recurrence in neural network wavefunctions for
   large-scale simulations of Heisenberg antiferromagnets on the square lattice*,
   [arXiv:2502.17144](https://arxiv.org/abs/2502.17144), sends causal directional
   context through a 2D recurrent representation before the probability and
   phase readouts.

The live-source phase audit also established that Moss and Option 5 use the same
readout family: a `Dense(2)` followed by `pi * softsign`, selection of the
observed spin, and a sum over sites. Therefore deleting the `pi` multiplier is
not a Moss-matching change and was stopped before implementation or training.

## Isolated transfers

The fixed vertical-hidden arm improved the parent Option-5 last-10 energy from
`-0.57449653` to `-0.58313025`, but did not reach bare Moss at `-0.65336870`.
It changed the recurrent hidden path, so that result alone cannot tell whether
the improvement came from probability modeling, phase modeling, or both.

Two sibling arms keep the parent recurrence exactly unchanged. They cache the
already-computed previous-row same-x hidden and add it only to either the phase
head input or the probability head input. Row starts are masked because the
upper site is already the immediate snake predecessor there; the shortcut is
added only where it creates a genuinely shorter non-chain path. No gradients are
stopped and no parameters are added.

The third sibling follows a caveat declared before the fixed vertical run. At
each of nine later-row starts, that arm feeds `h_chain + h_up` even though those
two tensors are the same predecessor. The corrected arm uses that predecessor
once at row starts and retains the successful sum everywhere else. This follows
the literature convention that unavailable horizontal boundary states are zero;
whether it improves TKAN is an untested transfer hypothesis.

These are diagnostic approximations, not reproductions of a full 2D TKAN or the
Moss cell. They do not inject the upper spin, cell state, or TKAN branch states,
and they reuse existing weights instead of learning directional matrices.
