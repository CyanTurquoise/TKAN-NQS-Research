# Option-5 vector KAN-to-candidate coupling

This arm replaces the successful scalar coupling strength with one zero-initialized
strength per H128 candidate channel. It otherwise exactly preserves the scalar
equation and context-aware fixed-vertical model. Total capacity is 60,516.

The matched protocol remains periodic L10, 100 samples, 500 Adam calls at 5e-4,
seed 101, full 20,000 connected configurations, no chunking, and no Marshall or
symmetry constraint.
