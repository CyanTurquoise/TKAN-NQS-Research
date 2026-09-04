# Seed 3353 result

Original Moss was trained for 2,000 updates. Each shared-WavKAN arm retained
the prior 500-update budget. All models use the same seed-3353 original-Moss
snapshot for every retained tensor; candidate and update WavKAN amplitudes are
also paired exactly. Lower energy is better.

## Outcomes

| Arm | Steps | Params | Last-10 at step 500 | Endpoint last-10 | Best E/N (step) | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 2000 | 60,344 | -0.42582430 | -0.46696379 | -0.47299755 (1882) | 192.11 s |
| Shared WavKAN candidate $W$ | 500 | 60,484 | -0.42757695 | -0.42757695 | -0.43209354 (481) | 3697.26 s |
| Shared WavKAN update $W_g$ | 500 | 60,484 | -0.43156874 | -0.43156874 | -0.43506348 (499) | 4049.90 s |
| Shared WavKAN carry $W_{merge}$ | 500 | 60,484 | -0.43393639 | -0.43393639 | -0.43626415 (494) | 3964.85 s |


## Contrasts

| Replacement | Delta at matched step 500 | Delta at requested endpoints |
| --- | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.00175264 | 0.03938684 |
| Shared WavKAN update $W_g$ | -0.00574444 | 0.03539505 |
| Shared WavKAN carry $W_{merge}$ | -0.00811209 | 0.03302740 |


The first delta compares both models at step 500. The requested-endpoint delta
compares WavKAN at step 500 with original Moss at step 2,000. They answer
different questions and must not be treated as the same estimator. This is a
training-trajectory comparison without an independent post-checkpoint
evaluation.
