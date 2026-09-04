# Figure QA

- PASS: both source curves contain exactly 200 sequential, finite rows.
- PASS: the protocols match on L10, periodic boundary, seed 101, 100 samples/update, 200 rows, and Adam learning rate 5e-4.
- PASS: Figure 1 includes all raw observations and identically computed trailing-10 means.
- PASS: Figure 2 uses identically computed trailing-10 means for both models.
- PASS: color and line style jointly distinguish the models.
- PASS: PDF, SVG, and 600-DPI PNG exports exist for both figures.
- PASS: no ribbon is presented as across-seed uncertainty; this is a one-seed descriptive comparison.
- PASS: the comparison labels the approximately-60k control as Moss H70, not hidden width H60.
- PASS: visual inspection found no clipped labels, hidden curves, or misleading axis truncation.
