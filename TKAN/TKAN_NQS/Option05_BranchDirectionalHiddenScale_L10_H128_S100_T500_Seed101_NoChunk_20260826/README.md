# Branchwise vertical-hidden strength

This arm keeps the upper-spin branch winner and learns five scalars controlling
how strongly each KAN branch weights the causal upper hidden relative to the chain
hidden. All scales initialize at 1, so the initial wavefunction is exact. Total
capacity is 60,435 parameters.

The matched protocol remains periodic L10, H128, 100 samples, 500 Adam calls at
5e-4, seed 101, full 20,000 connected configurations, no chunking, and no
Marshall or symmetry constraint.
