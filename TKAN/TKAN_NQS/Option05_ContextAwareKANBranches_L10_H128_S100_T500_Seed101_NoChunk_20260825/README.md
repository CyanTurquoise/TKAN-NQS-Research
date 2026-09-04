# Option-5 context-aware KAN branches

This copy-on-write arm starts from the best bare fixed-vertical Option 5. It adds
only five zero-initialized H128-to-A4 projections so each existing SineKAN branch
can see the mixed chain-plus-upper hidden context in addition to the previous
spin and its own D8 branch state.

The initial wavefunction is exactly the parent and the full model has 60,388
parameters, 44 above Moss. The matched run remains L10, H128, 100 samples, 500
Adam calls at 5e-4, seed 101, full 20,000-connected-configuration local energy,
no chunking, and no Marshall or symmetry constraints.
