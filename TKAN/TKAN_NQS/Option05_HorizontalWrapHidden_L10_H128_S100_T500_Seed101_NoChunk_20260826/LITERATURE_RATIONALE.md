# Literature rationale: causal horizontal periodic hidden context

## Primary-source facts

Moss et al., *Leveraging recurrence in neural network wavefunctions for
large-scale simulations of Heisenberg antiferromagnets on the square lattice*,
[arXiv:2502.17144v3](https://arxiv.org/html/2502.17144v3), define their periodic
2D recurrent cell with four nearest-neighbour hidden vectors and four one-hot
spins. All inputs begin at zero and become active only after their sites appear
earlier in the autoregressive sequence. Their periodic identities activate the
already-generated row-start state at the opposite horizontal boundary and the
already-generated first-row state at the opposite vertical boundary.

Hibat-Allah et al., *Recurrent Neural Network Wave Functions*,
[arXiv:2002.02973v4](https://arxiv.org/html/2002.02973v4), show that a 2D
autoregressive RNN can pass distinct horizontal and vertical causal hidden
states while retaining normalized ancestral sampling.

These papers support the general use of causal spatial hidden paths. They do
not test the TKAN equation below.

## Live-source gap

The current 0.12-initialized TKAN already contains the retained vertical
periodic spin and hidden channels. A horizontal periodic spin arm was tested
previously, but no completed arm cached and supplied the row-start hidden state
at the closing site of each row. This is the remaining literal periodic hidden
channel present in Moss but absent from the current TKAN.

## Isolated transfer

For SineKAN branch `k`, the arm adds only

```text
gamma_horizontal[k]
    * row_start_hidden
    @ branch_hidden_context_kernel[k]
```

when `scan_index mod L == L - 1`. The row-start hidden was computed earlier in
the same row, before sampling its own spin, so the path is causal. The branch
hidden-context projection is reused; only five scalar strengths are new. They
are initialized to zero, preserving the exact parent initial function and all
parent random weights.

## Evidence boundary

Moss uses distinct full direction-specific matrix blocks inside its recurrent
cell. This arm is narrower: it affects only the KAN branch pathway and ties the
high-dimensional transform to the existing hidden-context kernel. The choice is
a capacity-matched TKAN hypothesis, not a reproduction of Moss and not a
symmetry or Marshall constraint.
