# Direction-specific vertical spin for Option-5 KAN branches

This arm adds only five zero-initialized `2 -> 4` maps from the causal upper
one-hot spin into the existing SineKAN branches. It preserves the current winner
exactly at initialization and totals 60,430 parameters.

The matched run stays periodic L10, H128, 100 samples, 500 Adam calls at 5e-4,
seed 101, full 20,000 connected configurations, no chunking, and no Marshall or
symmetry constraint.
