# Matched L6 RNN64 versus corrected TKAN128 summary

## Setup

Both models were initialized from scratch with seed 101 on the same periodic
`6 x 6` square-lattice Heisenberg Hamiltonian. Each used 100 on-policy samples
per update, 100 optimizer updates, Adam learning rate `5e-4`, energy-sample
chunks of two, and bond chunks of 32. Each plotted row is measured immediately
before its corresponding update; row 100 is therefore the state after 99
updates. The saved checkpoint is after update 100 and was not re-evaluated.

- parityAffect baseline RNN: H64, 50,564 parameters, no adapter/features.
- corrected snake TKAN: H128, five branches `[0,1,2,3,4]`, 52,438 parameters.

The TKAN source contains the corrected `[K,B,D] -> [B,K,D]` branch transpose;
the experiment's regression test confirms batch independence.

## Descriptive result

| Model | First E/site | Final E/site | Best E/site | Last-10 mean | Training time | Post-trace step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RNN H64 | 0.33073404 | -0.52282498 | -0.52691481 | -0.50502407 | 322.14 s | 0.871 s |
| TKAN H128 | 0.47677056 | -0.06534080 | -0.08050937 | -0.05797072 | 835.03 s | 7.108 s |

The corrected TKAN clearly optimized: it crossed zero near update 70 and reduced
energy by `0.54211/site`. In this one seed and 100-step budget, however, the RNN
reduced energy faster and reached a last-ten mean lower by `0.44705/site`.

This is a finite-budget single-seed observation, not a general architecture
ranking. Sequential updates are correlated, and the plotted ribbons represent
within-update Monte Carlo standard errors rather than seed variability.

## Evidence

- Both complete 100-row CSVs, protocols, logs, results, and checkpoints are
  stored under `results/matched_l6_seed101_100steps_20260820/`.
- Eleven tests pass, including corrected multi-branch batch independence,
  normalization, gradients, VMC updates, checkpoints, and completed artifacts.
- Source verification passes for the parityAffect model/training/Hamiltonian and
  corrected TKAN core versions used by the comparison.
- Figure source QA passes 14 checks with no warning or failure.
- The analysis bundle is under `analysis-output/`.
