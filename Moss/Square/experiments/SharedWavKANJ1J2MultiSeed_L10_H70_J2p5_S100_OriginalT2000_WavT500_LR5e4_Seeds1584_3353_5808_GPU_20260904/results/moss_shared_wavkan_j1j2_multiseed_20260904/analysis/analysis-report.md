# Three-seed J1-J2 original-Moss extension

The same randomly selected seeds (1584, 3353, and 5808) were used for original
Moss and all three shared-WavKAN replacements. Original Moss was trained for
2,000 updates; WavKAN arms retained the preceding 500-update budget. Therefore
the matched-step and requested-endpoint comparisons are reported separately.

## Aggregate outcomes

| Arm | Steps | Last-10 at step 500, mean ± seed SD | Endpoint last-10, mean ± seed SD |
| --- | ---: | ---: | ---: |
| Original Moss | 2000 | -0.37093281 ± 0.09547592 | -0.45314885 ± 0.01248859 |
| Shared WavKAN candidate $W$ | 500 | -0.42698006 ± 0.00237148 | -0.42698006 ± 0.00237148 |
| Shared WavKAN update $W_g$ | 500 | -0.36777895 ± 0.10447205 | -0.36777895 ± 0.10447205 |
| Shared WavKAN carry $W_{merge}$ | 500 | -0.43095974 ± 0.00258319 | -0.43095974 ± 0.00258319 |


## Paired differences to original Moss

| Replacement | At step 500, mean ± seed SD | Requested endpoints, mean ± seed SD |
| --- | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.05604725 ± 0.09321403 | 0.02616879 ± 0.01151705 |
| Shared WavKAN update $W_g$ | 0.00315387 ± 0.00968782 | 0.08536990 ± 0.09546404 |
| Shared WavKAN carry $W_{merge}$ | -0.06002693 ± 0.09407312 | 0.02218910 ± 0.00998829 |


Negative differences favor WavKAN. The matched-step column compares all models
at update 500. The requested-endpoint column compares each WavKAN arm at update
500 with original Moss at update 2,000; it is not a matched-step causal
contrast. Seed SD uses the three independent run seeds. With n=3, no p-values
or confidence intervals are reported. Training rows within a run are correlated
optimizer states, and no independent post-checkpoint evaluation was added.
