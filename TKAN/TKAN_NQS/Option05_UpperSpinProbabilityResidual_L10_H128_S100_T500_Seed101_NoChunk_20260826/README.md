# Upper-spin probability-logit residual

This arm adds only a zero-initialized `2 -> 2` map from the causal upper spin to
the current probability logits. It retains the direction-specific upper-spin KAN
branch winner exactly at initialization and totals 60,434 parameters.

The matched protocol remains periodic L10, H128, 100 samples, 500 Adam calls at
5e-4, seed 101, full 20,000 connected configurations, no chunking, and no
Marshall or symmetry constraint.
