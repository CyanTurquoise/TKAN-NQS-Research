# Literature rationale: causal vertical-wrap spin and hidden

The vertical-wrap spin path improved the best bare TKAN to -0.64421618 last-10,
confirming that matching the periodic Hamiltonian with a causal final-row closure
matters. Moss supplies both the already-generated first-row spin and hidden state
across this boundary.

This arm retains the spin path and caches each first-row hidden. On the final row,
each branch receives `mu_i` times that hidden through its existing context matrix.
Five scales initialize at zero, preserving the complete winner. Total capacity is
60,475. This tied-map shortcut transfers Moss's pseudo-periodic hidden principle;
it is not an original TKAN feature.
