# Literature rationale: causal vertical-hidden injection

## Search and verification

The `paper-search-pro` agent path was queried using multidimensional-RNN, 2D
autoregressive-NQS, and square-lattice recurrence formulations. Four canonical
primary references were then verified directly in OpenAlex by DOI.

1. Graves, Fernández, and Schmidhuber, *Multi-Dimensional Recurrent Neural
   Networks* (2007),
   [arXiv:0705.2011](https://arxiv.org/abs/0705.2011).
   Multidimensional recurrence replaces a single chain predecessor with causal
   predecessor states from the data dimensions.
2. van den Oord et al., *Pixel Recurrent Neural Networks* (2016),
   [arXiv:1601.06759](https://arxiv.org/abs/1601.06759).
   Demonstrates that explicit spatial autoregressive context can model 2D joint
   distributions while retaining exact ancestral sampling.
3. Hibat-Allah et al., *Recurrent neural network wave functions* (2020),
   [doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358).
   Transfers multidimensional recurrent context to normalized autoregressive
   quantum states.
4. Moss et al., *Leveraging recurrence in neural network wavefunctions for
   large-scale simulations of Heisenberg antiferromagnets on the square lattice*
   (2025), [arXiv:2502.17144](https://arxiv.org/abs/2502.17144).
   Its Figure 1 and recurrent-cell discussion explicitly pass hidden information
   in two lattice directions while keeping unavailable future neighbours zero so
   the autoregressive ordering is not violated.

## Transfer to Option 5

The parent Option 5 receives one chain hidden state. A vertical lattice neighbour
is only available indirectly through many snake transitions. The present ablation
adds the already-generated hidden vector at the same x coordinate in the previous
row to the existing chain hidden vector before the unchanged recurrent kernel:

```text
baseline recurrent input: h_chain
variant recurrent input:  h_chain + h_up
```

Because the same recurrent kernel acts on the sum,
`U(h_chain + h_up) = U h_chain + U h_up`; this is a tied-weight,
parameter-neutral multidimensional recurrence. Only the main hidden input receives
the vertical connection. The spin input, cell carry, branch states, SineKAN paths,
heads, and all trainable variables remain unchanged.

This does not reproduce the full Moss cell, which has distinct directional slots,
cell-state handling, and pseudo-periodic connections. It isolates whether a direct
causal vertical hidden path alone explains part of the performance gap.

At the first site of each serpentine row, the chain predecessor is also the site
directly above, so the stated unit-sum intervention doubles that hidden vector at
those row boundaries. This is retained rather than silently masked because masking
would define a second intervention. A later ablation may isolate only distinct
vertical predecessors if this unit-sum test shows boundary-scale pathology.

The stored Option-5 hidden is computed before sampling the spin at its own site.
Consequently `h_up` summarizes the prefix that predicted the upper spin but does
not explicitly contain that upper one-hot spin. This arm tests a shorter vertical
prefix-memory path, not the full hidden-plus-spin multidimensional recurrence used
by Hibat-Allah or Moss. Adding the vertical spin would be a separate intervention.
