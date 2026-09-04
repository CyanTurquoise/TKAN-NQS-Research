# Figure contract

Core conclusion: determine whether evaluating all samples and bonds together
changes option-5 energy optimization and reduces wall-clock training time relative
to the frozen chunked run.

- Archetype: quantitative grid.
- Backend: Python/matplotlib exclusively.
- Final width: 183 mm.
- Hero evidence: both raw and trailing-10 energy-per-site curves across all 200 steps.
- Timing evidence: total recorded training time and the per-step timing trajectory.
- Source data: the two unmodified 200-row training CSV files and result JSON files.
- Statistics: one seed per method; descriptive differences only; no significance test.
- Reviewer risk: the two trajectories share seed and initialization but draw separate
  stochastic samples, so their 200 optimizer rows are not paired independent replicates.
- Export contract: SVG, PDF, 600-dpi TIFF, and 300-dpi PNG with editable vector text.
