# Directional spin-kernel initialization

The upper-spin and periodic-wrap-spin branch maps produced the largest structural
gains, yet both start at zero and must be learned from scratch. Their trained
per-entry scale is about 0.04. Recent RNN-NQS work shows that initialization scale
can materially change convergence. These siblings initialize only those 80
parameters with deterministic Gaussian std 0.02 or 0.04, while retaining the
0.12x probability-head initialization and every equation/parameter count.
