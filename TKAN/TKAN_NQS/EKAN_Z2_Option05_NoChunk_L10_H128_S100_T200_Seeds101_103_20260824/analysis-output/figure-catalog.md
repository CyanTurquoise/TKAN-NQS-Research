# Figure catalog

## Figure 1

- Filenames: `figures/figure-01-energy-per-site-vs-step.pdf`, `.svg`, `.png`.
- Purpose: Compare the complete energy trajectories while retaining seed-level variation.
- Data source: `combined-training.csv` and `step-summary.csv`.
- Caption draft: Energy per site versus training step for option 5, drop-in Z2 EKAN, and full Z2 EKAN. Thin lines are all three raw seed trajectories; thick lines are seed means and ribbons are +/- 1 SD across seeds (n=3). No smoothing is applied.
- Key observation: The observed endpoint ordering places Option 5 baseline lowest by the predeclared trailing-10 seed mean.
- Interpretation: The plot shows optimization dynamics and between-seed spread under the matched protocol; it does not supply independent evidence at each step.
- Implication: Use the trajectory to diagnose convergence behavior, then base comparison wording only on paired seed endpoints.
- Known caveat: Ribbons based on three seeds are descriptive and unstable.

## Figure 2

- Filenames: `figures/figure-02-endpoint-and-runtime.pdf`, `.svg`, `.png`.
- Purpose: Show paired primary endpoints and the computational cost observed in the same runs.
- Data source: `seed-summary.csv`.
- Caption draft: Paired seed-level comparison for (a) trailing-10 mean energy per site and (b) total training time. Gray lines connect the same seed across arms; colored squares and error bars show mean +/- 1 SD (n=3). Lower values are favorable in both panels.
- Key observation: The lowest endpoint mean is Option 5 baseline; the lowest runtime mean is Option 5 baseline.
- Interpretation: Pairing exposes whether the arm difference is directionally consistent across the three common seeds while keeping runtime overhead visible.
- Implication: Any accuracy-cost tradeoff should remain provisional until more paired seeds are run.
- Known caveat: n=3 is insufficient for a stable performance or runtime ranking.
