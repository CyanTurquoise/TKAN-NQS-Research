# Literature rationale: branchwise vertical-hidden strength

Multidimensional RNNs and 2D recurrent NQS use distinct transformations for
different causal spatial predecessors. The current best TKAN instead gives each
KAN branch a learned map of the sum `h_chain + h_upper`, so the branch cannot
distinguish whether a hidden feature arrived horizontally or vertically.

This arm retains the successful direction-specific upper-spin branch maps and
introduces one scalar per KAN branch:
`W_i(h_chain + lambda_i h_upper)`. Every lambda starts at 1, preserving the full
winner exactly. Five parameters yield 60,435 total, 91 above Moss. The main gates
continue to see the unchanged hidden sum.

This transfers only the direction-separation principle from Graves-style MDRNNs,
Hibat-Allah et al., and Moss et al. A scalar tied to the existing branch matrix is
a deliberately capacity-matched approximation, not a published architecture.
