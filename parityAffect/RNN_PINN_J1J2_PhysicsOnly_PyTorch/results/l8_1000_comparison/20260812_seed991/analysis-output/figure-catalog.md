# Figure catalog

## figure-01-training-energy.pdf

- Purpose: compare finite-budget optimization trajectories and show both PINN conditions.
- Data source: the two 1000-step training CSV files.
- Caption requirements: sampled energy/site, one seed, no smoothing or error ribbon; g=0.5 uses a different Hamiltonian.
- Key observation: compare endpoint and trajectory shape, not individual noisy steps.
- Interpretation: shows optimization behavior but cannot establish seed-level robustness.

## figure-02-pinn-residuals.pdf

- Purpose: determine whether both PINN residual metrics remain finite and decrease during training.
- Data source: PINN training.csv.
- Caption requirements: log y-axis, per-site residuals, weights are not applied to plotted values.
- Key observation: inspect stationary variance and coupling-gradient residual trends together.
- Interpretation: both metrics remain finite and fall from mid-run peaks, but end roughly nine times above step 1; this is a stability diagnostic, not an energy-causality claim.

## figure-03-final-g0-comparison.pdf

- Purpose: display the directly comparable final g=0 energy estimates.
- Data source: 10,000-sample final evaluations.
- Caption requirements: points are one trained seed; bars are Monte Carlo SE conditional on that state; the energy axis is zoomed and does not include zero.
- Key observation: lower energy is better and the vertical separation is the primary numeric contrast.
- Interpretation: establishes the seed-991 finite-budget outcome only.
