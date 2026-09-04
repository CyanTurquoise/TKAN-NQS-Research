# Separate vertical-hidden KAN-branch maps

This arm keeps the upper-spin branch winner and adds a zero-initialized
`[5,128,4]` correction so vertical hidden context can use a different map from
chain context. The initial wavefunction is exact; total capacity is 62,990.

The matched protocol remains periodic L10, H128, 100 samples, 500 Adam calls at
5e-4, seed 101, full 20,000 connected configurations, no chunking, and no
Marshall or symmetry constraint.
