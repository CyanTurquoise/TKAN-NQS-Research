# Figure catalog

All figures are single-option training-dynamics records. No benchmark line or cross-option uncertainty is added.

## Option 01 · independent initialization

- Files: `option_01_independent_init/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_01_independent_init`.
- Data source: `option_01_independent_init/training.csv` (SHA-256 `e9e6b548a3206c649cb3f66b9af6da3510568f9212713d09ab112f0e0e3e7bce`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.47582489, final=-0.16059822, best=-0.17471006 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 02 · wider spline branch

- Files: `option_02_wide_spline/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_02_wide_spline`.
- Data source: `option_02_wide_spline/training.csv` (SHA-256 `449a6155a1bcb8aa296a5f8bc0900390c3c79d4b3eeb1c102ba67cf446c597cc`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.45916103, final=-0.49271542, best=-0.50425014 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 03 · SineKAN phase head

- Files: `option_03_sine_phase_head/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_03_sine_phase_head`.
- Data source: `option_03_sine_phase_head/training.csv` (SHA-256 `1dd4b93b9d002b2e9277cc65a933dfa919f0d8f6eb311ee64b900d89eb9dcdd7`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.47384289, final=-0.16130995, best=-0.18680012 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 04 · shallow SineKAN branch

- Files: `option_04_shallow_sine/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_04_shallow_sine`.
- Data source: `option_04_shallow_sine/training.csv` (SHA-256 `25d71cd51e015fc3fd1e19aab9a30bb399c1214a6ced6d265de49c8e1ae7248b`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.48836166, final=-0.38612698, best=-0.38997807 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 05 · wider SineKAN branch

- Files: `option_05_wide_sine/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_05_wide_sine`.
- Data source: `option_05_wide_sine/training.csv` (SHA-256 `a74af770bf280253f475645864bfad2b52f0c9f1b5b6f4f6de8fa22c5ef14d7c`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.49147282, final=-0.58182076, best=-0.58182076 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 06 · hybrid spline–sine branches

- Files: `option_06_hybrid/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_06_hybrid`.
- Data source: `option_06_hybrid/training.csv` (SHA-256 `e89cd35ca70816a49e49d481ff8460e078e0a55fef3d09c8d139687611175021`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.48869717, final=-0.49351215, best=-0.49733067 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.

## Option 07 · deep SineKAN branch

- Files: `option_07_deep_sine/figures/energy_vs_steps.png|svg|pdf|tiff`
- Purpose: document all 200 raw energy/site observations for `option_07_deep_sine`.
- Data source: `option_07_deep_sine/training.csv` (SHA-256 `3cfd5ace925645c1d727c36b23dfa2348ee92c054dec55e189fdc9e8a16514bd`).
- Caption requirements: state L=10, H=128, 100 samples/update, 200 rows, seed 101; define the optional trailing-10 line and within-update MC SEM.
- Key observation: first=0.49625336, final=-0.52699196, best=-0.53858841 energy/site.
- Interpretation checklist: inspect direction, transient instability, endpoint, and whether the best value is sustained near the end.
- Caveat: one seed; temporal rows are not independent replicates; the SEM band is within-update only.
