# Literature rationale: causal vertical-spin injection

The same verified multidimensional-RNN and 2D autoregressive-NQS search used for
the vertical-hidden arm also identifies a second distinct missing signal. Graves
et al. ([arXiv:0705.2011](https://arxiv.org/abs/0705.2011)) and PixelRNN
([arXiv:1601.06759](https://arxiv.org/abs/1601.06759)) establish causal spatial
predecessors under exact autoregressive ordering. Hibat-Allah et al.
([PRR 2, 023358](https://doi.org/10.1103/PhysRevResearch.2.023358)) and Moss et al.
([arXiv:2502.17144](https://arxiv.org/abs/2502.17144)) pass both the hidden vector
and the local spin from already generated horizontal and vertical neighbours.

The vertical-hidden arm tested only a prefix-memory shortcut because Option 5
computes its hidden before sampling the spin at that site. This separate arm tests
only the explicit upper one-hot spin:

```text
baseline cell input: previous_chain_spin
variant cell input:  previous_chain_spin + upper_spin
```

The existing `2 x 3H` input kernel is reused, making this a tied-direction,
parameter-neutral transfer. No hidden, cell, or branch state is changed. At the
first site of every serpentine row the chain predecessor and upper spin are the
same site, so the unit-sum input becomes twice that one-hot vector. This is kept
as part of the declared intervention; masking or rescaling it would be a separate
ablation.
