# Literature rationale: separate vertical-hidden branch maps

Graves-style multidimensional recurrence and the 2D RNN-NQS constructions of
Hibat-Allah et al. and Moss et al. use distinct learned transformations for
different causal spatial directions. The current winner instead maps
`h_chain + h_upper` through one tied branch matrix. A five-scalar direction
rescaling failed, but it cannot rotate or select different hidden features.

This arm retains the exact winner and adds one independent zero-initialized
`128 -> 4` vertical correction per KAN branch. Its effective vertical map becomes
`C_i + V_i` while the chain remains `C_i`. The initial wavefunction is exact.
The 2,560 new parameters produce 62,990 total, 4.39% above Moss; capacity is thus
a declared confound. This is the closest branch-level approximation to distinct
directional matrices, not a published TKAN equation.
