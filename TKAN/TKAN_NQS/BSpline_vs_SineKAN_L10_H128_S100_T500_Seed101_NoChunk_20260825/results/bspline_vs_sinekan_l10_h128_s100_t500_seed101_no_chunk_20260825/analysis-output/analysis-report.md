# Matched B-spline and SineKAN TKAN-NQS diagnostic

Both unchanged models were run at L=10, H=128, seed 101 with 100 samples per
update, 500 Adam updates, a constant learning rate of 5e-4, periodic boundaries,
and no Marshall or other imposed symmetry constraint.

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Wide B-spline | 57,388 | -0.5001846695 | -0.5298989105 | -0.4993273811 | 197.135 |
| Wide SineKAN | 57,828 | -0.5669020844 | -0.5851843262 | -0.5744965286 | 93.339 |

This is a one-seed finite-budget diagnostic. Sequential training rows are
correlated, and no independent post-checkpoint evaluation or significance test
was performed.
