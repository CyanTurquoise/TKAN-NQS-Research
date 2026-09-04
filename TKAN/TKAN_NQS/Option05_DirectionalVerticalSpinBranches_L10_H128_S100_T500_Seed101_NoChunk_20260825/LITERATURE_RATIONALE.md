# Literature rationale: direction-specific upper spin in KAN branches

Hibat-Allah et al.
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358))
and Moss et al. ([arXiv:2502.17144](https://arxiv.org/abs/2502.17144)) both
pass causal lattice-neighbor spins as well as hidden states through their 2D
recurrent NQS representations. Option 5 originally sees only the immediate snake
spin; its direct upper-site spin can be up to many recurrent transitions away.

The earlier parameter-neutral upper-spin arm summed the upper and chain one-hot
vectors before every existing input map. It collapsed and lost direction identity:
opposite spins both became `[1,1]`, and row turns doubled one vector. That result
does not test a distinct upper-spin map.

This arm starts from the current signed-cell-write winner and adds one separate
`2 -> 4` zero-initialized upper-spin projection to each of five KAN branches. It
does not touch the main gates. The zero kernel preserves the complete parent
wavefunction; 40 parameters yield 60,430 total, 86 above Moss. The exact equation
is an NQS transfer hypothesis, not an original TKAN feature.
