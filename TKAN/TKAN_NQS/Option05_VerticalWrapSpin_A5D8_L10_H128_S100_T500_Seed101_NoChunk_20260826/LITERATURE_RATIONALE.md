# Literature rationale: widen the KAN input bottleneck

The architecture audit found that the five KAN branches were a small output-gate
bottleneck. Giving them H128 lattice context and direction-specific spins produced
the largest gains, but each still compresses those signals into only A=4 values
before the SineKAN transform.

This arm changes only that configured width from A=4 to A=5 while keeping D=8,
five G8 SineKAN branches, H128, and the successful vertical-wrap-spin topology.
It adds 1,070 parameters for 61,540 total (1.98% above Moss). Because tensor shapes
change, the initial function cannot be identical; capacity is a declared confound.
KAN literature permits variable widths but does not predict this NQS result.
