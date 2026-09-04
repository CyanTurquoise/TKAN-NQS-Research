# Moss initialization-package cumulative sequence

This isolated seed-101 experiment starts from the successful reset-on,
independent-update factorial-D model and cumulatively removes the remaining
Moss initialization package:

| Stage | Heads | `Wmerge` | Candidate kernel/bias |
| --- | --- | --- | --- |
| S0 `moss_package` | Moss | Moss | Moss |
| S1 `independent_heads` | former direct GRU | Moss | Moss |
| S2 `independent_heads_merge` | former direct GRU | former direct GRU | Moss |
| S3 `fully_independent_package` | former direct GRU | former direct GRU | former direct GRU |

Update and reset tensors remain the successful factorial-D independent draws in
every arm, and reset alpha remains 1. Consequently S3 is a controlled hybrid,
not a literal reconstruction of the former failed direct-GRU initialization.
Replacement tensors were reconstructed by instantiating the exact former source
and seed under the same TensorFlow environment on GPU 1.

Every stage has 80,574 trainables and retains the same periodic L10, H70,
100-sample, 500-step, Adam 5e-4, seed-101 complex-wavefunction protocol, with
Marshall/U(1)/C4v/parity/annealing off, probability floor 1e-10, and elementwise
gradient clipping [-10,10]. Final checkpoints receive independent 2,000-sample
evaluation with energy decomposition and support/gate diagnostics.

Adjacent differences are conditional on the earlier replacements and therefore
order-dependent. They are descriptive one-seed results, not independent main
effects or statistical evidence across initializations.

## Completed result

| Stage | Last-10 train E/N | Fresh 2,000-sample E/N | Exact Neel |
| --- | ---: | ---: | ---: |
| S0 Moss package | -0.65339728 | -0.65271360 | 0.000 |
| S1 independent heads | -0.49017490 | -0.49006030 | 0.571 |
| S2 + independent `Wmerge` | -0.65271907 | -0.65369678 | 0.000 |
| S3 + independent candidate | -0.49139904 | -0.49154493 | 0.569 |

The sequence alternates between quantum and classical basins. Head replacement
is the first collapse trigger in this order, but replacing `Wmerge` rescues the
same heads; subsequently replacing the candidate tensors collapses again. This
supports initialization compatibility among candidate, carry, and readout
coordinates rather than a universally good individual tensor.
