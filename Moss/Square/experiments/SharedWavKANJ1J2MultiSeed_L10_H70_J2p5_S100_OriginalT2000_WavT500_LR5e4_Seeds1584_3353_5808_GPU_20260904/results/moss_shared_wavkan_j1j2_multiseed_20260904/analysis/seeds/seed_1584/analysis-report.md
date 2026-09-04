# Seed 1584 result

Original Moss was trained for 2,000 updates. Each shared-WavKAN arm retained
the prior 500-update budget. All models use the same seed-1584 original-Moss
snapshot for every retained tensor; candidate and update WavKAN amplitudes are
also paired exactly. Lower energy is better.

## Outcomes

| Arm | Steps | Params | Last-10 at step 500 | Endpoint last-10 | Best E/N (step) | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 2000 | 60,344 | -0.26068704 | -0.44266010 | -0.44828156 (1934) | 192.23 s |
| Shared WavKAN candidate $W$ | 500 | 60,484 | -0.42436716 | -0.42436716 | -0.42740753 (497) | 3457.72 s |
| Shared WavKAN update $W_g$ | 500 | 60,484 | -0.24721300 | -0.24721300 | -0.24835011 (444) | 3455.18 s |
| Shared WavKAN carry $W_{merge}$ | 500 | 60,484 | -0.42930546 | -0.42930546 | -0.43500591 (478) | 3373.48 s |


## Contrasts

| Replacement | Delta at matched step 500 | Delta at requested endpoints |
| --- | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.16368012 | 0.01829293 |
| Shared WavKAN update $W_g$ | 0.01347404 | 0.19544710 |
| Shared WavKAN carry $W_{merge}$ | -0.16861842 | 0.01335464 |


The first delta compares both models at step 500. The requested-endpoint delta
compares WavKAN at step 500 with original Moss at step 2,000. They answer
different questions and must not be treated as the same estimator. This is a
training-trajectory comparison without an independent post-checkpoint
evaluation.
