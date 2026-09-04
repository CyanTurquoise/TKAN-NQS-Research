# Literature rationale: upper spin in the main recurrent logits

The 2D RNN-NQS literature passes both causal neighbor spins and hidden states into
the recurrent representation: Hibat-Allah et al.
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358))
and Moss et al. ([arXiv:2502.17144](https://arxiv.org/abs/2502.17144)).

The preceding direction-specific branch-only upper-spin map produced the largest
matched gain, reaching -0.63780022 last-10 with only 40 new parameters. A fixed
tied input sum had previously failed, so direction-specific learned maps are the
supported mechanism.

This arm retains that winner and adds one separate zero-initialized `2 -> 3H` map
of the causal upper spin to the ordinary input, forget, and candidate logits. It
preserves the complete initial wavefunction and adds 768 parameters, for 61,198
total (1.42% above Moss). The gate-wide placement is a new TKAN-NQS hypothesis;
the cited papers motivate explicit upper-spin context, not this exact equation.
