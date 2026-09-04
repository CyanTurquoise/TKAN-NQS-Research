# Shared-WavKAN parameter-matched Moss sequence: validated result

## Scope

This comparison keeps the periodic H70 Moss workflow fixed and replaces exactly
one recurrent affine map per shared-WavKAN arm. Each replacement keeps per-edge
amplitudes but ties scale and translation across the input edges of each output.
The three replacements are independent, not cumulative. Negative energy
differences relative to original Moss are better.

## Training summary

| Arm | Parameters | Final E/N | Best E/N (step) | Last-10 E/N | Last-50 E/N | Recorded time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 60,344 | -0.65190445 | -0.66038757 (472) | -0.65258155 | -0.65486329 | 43.09 s |
| Shared WavKAN candidate $W$ | 60,484 | -0.65747032 | -0.66347023 (466) | -0.65798502 | -0.65747074 | 1756.84 s |
| Shared WavKAN update $W_g$ | 60,484 | -0.65399002 | -0.66028481 (472) | -0.65630934 | -0.65620054 | 1755.13 s |
| Shared WavKAN carry $W_{merge}$ | 60,484 | -0.64813133 | -0.65313339 (483) | -0.64940565 | -0.64845809 | 1715.37 s |


## Direct contrasts to original Moss

| Replacement | Delta last-10 E/N | Delta last-50 E/N | Parameter ratio | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.00540347 | -0.00260744 | 1.002x | 40.773x |
| Shared WavKAN update $W_g$ | -0.00372779 | -0.00133725 | 1.002x | 40.734x |
| Shared WavKAN carry $W_{merge}$ | +0.00317590 | +0.00640520 | 1.002x | 39.811x |


## Evidence boundary

This is one training seed per arm under a finite 500-update budget. Training rows
are correlated optimizer states, not independent replicates. Within-step error
bands describe Monte Carlo uncertainty for that update and are not between-seed
confidence intervals. Each shared-WavKAN arm has 60,484 trainables versus
60,344 for original Moss, a 140-parameter (0.232%) difference. This removes the
large count confound from the preceding full per-edge experiment, but the tied
scale/translation map is a constrained WavKAN derivative. No independent
post-checkpoint evaluation is included in this analysis.
