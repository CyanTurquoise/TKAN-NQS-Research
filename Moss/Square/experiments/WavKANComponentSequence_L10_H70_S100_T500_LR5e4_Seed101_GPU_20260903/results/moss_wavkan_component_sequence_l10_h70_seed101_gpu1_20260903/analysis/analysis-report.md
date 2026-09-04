# Moss WavKAN component sequence: validated result

## Scope

This comparison keeps the periodic H70 Moss workflow fixed and replaces exactly
one recurrent affine map per WavKAN arm. The three replacements are independent,
not cumulative. Negative energy differences relative to original Moss are better.

## Training summary

| Arm | Parameters | Final E/N | Best E/N (step) | Last-10 E/N | Last-50 E/N | Recorded time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 60,344 | -0.65281143 | -0.65931778 (472) | -0.65321245 | -0.65353615 | 64.26 s |
| WavKAN candidate $W$ | 100,664 | -0.65895042 | -0.66282013 (398) | -0.65828516 | -0.65838470 | 1926.49 s |
| WavKAN update $W_g$ | 100,664 | -0.65430534 | -0.66058060 (475) | -0.65592606 | -0.65646452 | 1822.64 s |
| WavKAN carry $W_{merge}$ | 99,544 | -0.65763748 | -0.66077927 (426) | -0.65695039 | -0.65538822 | 1825.07 s |


## Direct contrasts to original Moss

| Replacement | Delta last-10 E/N | Delta last-50 E/N | Parameter ratio | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| WavKAN candidate $W$ | -0.00507271 | -0.00484855 | 1.668x | 29.979x |
| WavKAN update $W_g$ | -0.00271362 | -0.00292837 | 1.668x | 28.363x |
| WavKAN carry $W_{merge}$ | -0.00373794 | -0.00185207 | 1.650x | 28.401x |


## Evidence boundary

This is one training seed per arm under a finite 500-update budget. Training rows
are correlated optimizer states, not independent replicates. Within-step error
bands describe Monte Carlo uncertainty for that update and are not between-seed
confidence intervals. Parameter counts differ, especially between affine Moss
and WavKAN arms, so the result isolates placement under the requested
architecture but does not isolate parameter count. No independent
post-checkpoint evaluation is included in this analysis.
