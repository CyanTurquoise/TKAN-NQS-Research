# Seed 5808 result

Original Moss was trained for 2,000 updates. Each shared-WavKAN arm retained
the prior 500-update budget. All models use the same seed-5808 original-Moss
snapshot for every retained tensor; candidate and update WavKAN amplitudes are
also paired exactly. Lower energy is better.

## Outcomes

| Arm | Steps | Params | Last-10 at step 500 | Endpoint last-10 | Best E/N (step) | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 2000 | 60,344 | -0.42628710 | -0.44982266 | -0.46028351 (1723) | 237.81 s |
| Shared WavKAN candidate $W$ | 500 | 60,484 | -0.42899607 | -0.42899607 | -0.43686592 (457) | 4051.40 s |
| Shared WavKAN update $W_g$ | 500 | 60,484 | -0.42455511 | -0.42455511 | -0.43049461 (447) | 4058.42 s |
| Shared WavKAN carry $W_{merge}$ | 500 | 60,484 | -0.42963738 | -0.42963738 | -0.43341400 (497) | 3962.49 s |


## Contrasts

| Replacement | Delta at matched step 500 | Delta at requested endpoints |
| --- | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.00270898 | 0.02082659 |
| Shared WavKAN update $W_g$ | 0.00173199 | 0.02526756 |
| Shared WavKAN carry $W_{merge}$ | -0.00335028 | 0.02018528 |


The first delta compares both models at step 500. The requested-endpoint delta
compares WavKAN at step 500 with original Moss at step 2,000. They answer
different questions and must not be treated as the same estimator. This is a
training-trajectory comparison without an independent post-checkpoint
evaluation.
