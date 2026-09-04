# Figure catalog

## figure-01-energy-vs-steps

- Purpose: directly compare complete matched energy trajectories.
- Data: all 100 rows from each authoritative training CSV.
- Caption requirements: L6 periodic Heisenberg, seed 101, 100 samples/update,
  Adam 5e-4; raw points are faint, thick lines are trailing ten-step means,
  ribbons are within-update Monte Carlo standard errors.
- Interpretation: compare optimization speed and attained finite-budget energy.
- Caveat: one seed; no architecture-level significance claim.

## figure-02-change-from-initial

- Purpose: compare movement from each model's own starting state.
- Data: the same complete trajectories after subtracting update-1 energy.
- Caption requirements: more negative values indicate larger energy reduction.
- Interpretation: separates optimization movement from unequal initialization.
- Caveat: the subtraction does not make the models statistically paired.
