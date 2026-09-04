# Literature rationale: rank-4 direction-specific vertical gates

Verified MDRNN, PixelRNN, Hibat-Allah RNN-NQS, and Moss references use distinct
directional transformations for causal spatial predecessors. The fixed shortcut
showed that upper-row hidden context helps, while a trainable diagonal strength did
not. The remaining isolated difference is directional feature mixing.

A full second `128 x 384` matrix would add 49,152 parameters. This arm uses a
rank-4 factorization instead:

```text
gates = xW + h_chain U + (h_up A) B + b
A: 128 x 4, B: 4 x 384
```

It adds 2,048 parameters, producing 59,876 total—still below bare Moss's 60,344.
No vertical spin, cell, or branch state is added; all other Option-5 logic and the
bare no-chunk protocol remain unchanged. This is a capacity-controlled low-rank
approximation to the independent directional maps used in prior multidimensional
RNNs, not a full Moss reproduction.
