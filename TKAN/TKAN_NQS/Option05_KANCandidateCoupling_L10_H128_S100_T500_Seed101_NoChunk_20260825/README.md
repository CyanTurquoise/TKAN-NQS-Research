# Option-5 scalar KAN-to-candidate coupling

This copy-on-write arm starts from the current best context-aware-branch model.
It adds one zero-initialized scalar so the existing KAN aggregate logit can also
shift the main candidate preactivation. The initial wavefunction is exactly the
winner, and the complete model has 60,389 parameters, 45 above Moss.

The matched run remains periodic L10, H128, 100 samples, 500 Adam calls at 5e-4,
seed 101, the full 20,000 connected configurations, no chunking, and no Marshall
or symmetry constraint.
