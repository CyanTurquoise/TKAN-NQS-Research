# J1-J2 shared-WavKAN parameter-matched sequence: validated result

## Scope

This comparison keeps the periodic H70 Moss model and training protocol fixed,
changes the VMC Hamiltonian to the square J1-J2 model with J1=1 and J2=0.5,
and replaces exactly one recurrent affine map per shared-WavKAN arm. Both
diagonal directions are included, giving 200 J1 and 200 J2 bonds. The three
replacements are independent, not cumulative. Negative energy differences
relative to original Moss are better.

## Training summary

| Arm | Parameters | Final E/N | Best E/N (step) | Last-10 E/N | Last-50 E/N | Recorded time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Moss | 60,344 | -0.42852367 | -0.43159348 (493) | -0.42866120 | -0.42732443 | 60.70 s |
| Shared WavKAN candidate $W$ | 60,484 | -0.46972645 | -0.47143120 (495) | -0.46823758 | -0.46585844 | 3457.68 s |
| Shared WavKAN update $W_g$ | 60,484 | -0.43377316 | -0.43575672 (457) | -0.42966502 | -0.43002263 | 3481.40 s |
| Shared WavKAN carry $W_{merge}$ | 60,484 | -0.43097885 | -0.43699852 (424) | -0.43215224 | -0.42885533 | 3675.76 s |


## Direct contrasts to original Moss

| Replacement | Delta last-10 E/N | Delta last-50 E/N | Parameter ratio | Time ratio |
| --- | ---: | ---: | ---: | ---: |
| Shared WavKAN candidate $W$ | -0.03957638 | -0.03853402 | 1.002x | 56.967x |
| Shared WavKAN update $W_g$ | -0.00100382 | -0.00269820 | 1.002x | 57.358x |
| Shared WavKAN carry $W_{merge}$ | -0.00349105 | -0.00153091 | 1.002x | 60.560x |


## Operational timing qualification

Energy comparisons use all 500 ordered rows from every arm. Runtime totals,
however, need two qualifications. The update-gate process was interrupted
after its saved step-300 checkpoint and resumed at step 301; step 301 therefore
includes a second TensorFlow trace (33.19 s). The carry arm later overlapped an
unrelated workload on the same physical GPU. Its median step time was 6.6934 s
over steps 1--300 and 7.3617 s over steps 301--500, so its raw total must not be
used to rank implementation speed.

The clean post-trace medians were 0.08585 s for original Moss, 6.86230 s for
candidate `W`, and 6.85670 s for update `Wg`; the carry arm's early-window
median was 6.69342 s. Figure 4 marks the resumed and contended arms. These
qualifications affect timing interpretation, not the recorded energy rows.


## Evidence boundary

This is one training seed per arm under a finite 500-update budget. Training rows
are correlated optimizer states, not independent replicates. Within-step error
bands describe Monte Carlo uncertainty for that update and are not between-seed
confidence intervals. Each shared-WavKAN arm has 60,484 trainables versus
60,344 for original Moss, a 140-parameter (0.232%) difference. This removes the
large count confound from the preceding full per-edge experiment, but the tied
scale/translation map is a constrained WavKAN derivative. No independent
post-checkpoint evaluation is included in this analysis. At J2/J1=0.5 the
classical Néel and stripe product states both have E/N=-0.25; this is only a
visual reference, not the quantum ground-state energy.
