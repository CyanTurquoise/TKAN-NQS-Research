# Literature rationale: causal periodic boundary spin paths

The periodic Moss recurrence does more than use local left/up predecessors. At a
row-closing site it can reuse the already-generated first site of that row across
the horizontal periodic boundary; on the final row it can reuse the first-row
same-column site across the vertical periodic boundary. These connections remain
causal and align the autoregressive network topology with the periodic
Hamiltonian.

All TKAN arms so far use only open causal predecessor topology. These two sibling
arms retain the row-turn winner and add one separate zero-initialized `2 -> 4`
boundary-spin map per KAN branch. One tests horizontal row closure; the other
tests vertical first/final-row closure. Each adds 40 parameters, totals 60,470,
and preserves the winner exactly at initialization.

This transfers the pseudo-periodic causal-neighbor principle from Moss; it is not
part of original time-series TKAN.
