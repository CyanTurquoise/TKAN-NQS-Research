# Statistics appendix

- Independent training seeds per arm: 1 (`seed=101`).
- Training rows per arm: 500, retained without filtering.
- Hero smoothing: trailing-10 arithmetic mean for visualization and summary.
- Tail window: steps 350 through 500 inclusive.
- Error bands: within-step local-energy standard error, `std/sqrt(100)`.
- No p-values or between-seed confidence intervals are reported.
- Lower energy per site is better; non-finite trajectories invalidate an arm.
- The energy in row `k` was sampled before optimizer update `k`.
- Hamiltonian: periodic square J1-J2 with J1=1, J2=0.5, 400 total bonds.
- Classical product-state reference: E/N=-0.25 for both Néel and stripe order.
