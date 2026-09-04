# Literature rationale: causal vertical TKAN branch substates

Original TKAN ([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)) gives every
RKAN branch its own recurrent submemory and feeds that branch's prior substate to
its next input (Eqs. 8-10). Multidimensional RNN wavefunctions replace a single
chain predecessor with causal predecessor states along each spatial dimension;
see Hibat-Allah et al.
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).

The scalar KAN-to-candidate winner already carries a causal previous-row H128
hidden state, but all five D8 RKAN memories still propagate only along the snake.
This arm adds a non-trainable `[L,B,5,8]` frontier. Each branch receives its chain
substate plus the stored same-x previous-row substate; the main cell remains
chain-only, and the unchanged cell writes its actual new substates back to the
frontier. No variables or equations are added.

This exact state sum is not published. It retains the parent convention that the
coincident chain and upper predecessor is doubled at each row turn. The arm is a
parameter-neutral NQS transfer hypothesis, not a faithful multidimensional TKAN.
