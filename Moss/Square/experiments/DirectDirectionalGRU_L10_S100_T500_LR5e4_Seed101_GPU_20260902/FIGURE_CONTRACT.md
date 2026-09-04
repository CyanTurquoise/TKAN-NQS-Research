# Figure contract

- Core conclusion: determine whether direct four-direction state projections
  restore finite-budget escape from the classical Neel basin at equal hidden
  width or approximately equal parameter count.
- Archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Final width: 188 mm, with editable SVG/PDF and 600-dpi PNG/TIFF.
- Hero evidence: full energy-per-site trajectories and trailing-10 means versus
  optimizer step for Moss H70, direct GRU H70, and direct GRU H60.
- Validation evidence: energy versus cumulative recorded time and steps
  350--500 tail behavior.
- Controls: parameter counts, per-step timing, source/protocol verification,
  and the previously measured merge-first H70 trajectory as supplemental
  structural context.
- Statistics: one seed per arm; within-step Monte Carlo SEM may be shown but is
  not seed uncertainty; no inferential test or confidence interval.
- Source data: every unfiltered row from both new runs plus the verified prior
  fresh Moss control.
- Reviewer risks: the H70 arm adds 33.5% parameters over Moss; the H60 arm
  changes width; the Moss comparator is reused from the immediately preceding
  fresh process; no independent post-checkpoint evaluation is performed.
