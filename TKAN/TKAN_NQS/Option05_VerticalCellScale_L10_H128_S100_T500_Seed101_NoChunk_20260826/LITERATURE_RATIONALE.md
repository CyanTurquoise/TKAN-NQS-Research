# Literature rationale: learned causal upper-cell carry

Multidimensional LSTM-style recurrence combines causal predecessor memory states,
while the current TKAN winner carries only its H hidden vertically. Directly
summing all branch substates failed, so this arm isolates the main cell alone and
lets optimization choose its strength.

It adds one zero-initialized scalar `gamma` and passes
`c_chain + gamma*c_upper` to the unchanged cell. The row-turn spin reset, hidden
and upper-spin paths, KAN candidate/cell-write routes, and heads are unchanged.
The initial wavefunction is exact and total capacity is 60,431. This tied scalar
carry is a new NQS approximation, not a published TKAN equation.
