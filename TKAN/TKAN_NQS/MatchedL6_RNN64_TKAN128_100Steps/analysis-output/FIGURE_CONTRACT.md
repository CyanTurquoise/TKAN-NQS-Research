# Matched training-curve figure contract

Core conclusion: Under one matched fresh-start L6/seed-101 protocol, the figure
shows how quickly and how far the H64 parityAffect RNN and corrected five-branch
H128 snake TKAN reduce their on-policy mean energy during 100 VMC updates.

Figure archetype: quantitative grid.

Backend: Python/matplotlib only.

Target/output: double-column scientific figure, approximately 180 mm wide,
with editable SVG and PDF plus 600-dpi TIFF and PNG preview.

Panel map:

- Figure 1: complete raw energy-per-site curves for both models. Faint ribbons
  show Monte Carlo standard error within each 100-sample update; thicker lines
  show ten-step rolling means without hiding raw observations.
- Figure 2: energy change relative to each model's own first recorded update,
  preserving all 100 points. This isolates optimization movement from unequal
  initial energies.

Evidence hierarchy:

- hero evidence: all 100 raw energy means for each model;
- supporting evidence: rolling trend and change-from-initial curves;
- controls: identical lattice, Hamiltonian, seed, updates, sampling count,
  learning rate, energy/bond chunking, and near-matched parameter count.

Statistics:

- unit of analysis: one seed-level training run per model;
- each point: mean local energy over 100 on-policy samples before that update;
- ribbon: within-update standard error, not between-seed uncertainty;
- report first, final, best, last-ten mean, linear slope, and runtime;
- no significance test or general model-superiority claim is valid with one seed.

Source data: both complete 100-row `training.csv` files. No rows may be removed.

Image integrity: no interpolation, point deletion, or selective smoothing. The
rolling mean is explicitly labelled and raw points remain visible.

Reviewer risks: sequential updates are correlated; within-update Monte Carlo
errors do not represent run-to-run variability; hidden widths differ even though
parameter counts are within four percent; corrected five-branch TKAN is a new
configuration relative to the earlier one-branch snake model.
