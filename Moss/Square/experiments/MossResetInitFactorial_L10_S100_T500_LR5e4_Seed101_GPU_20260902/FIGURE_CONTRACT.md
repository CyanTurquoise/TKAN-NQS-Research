# Figure contract

- Core conclusion: identify, within paired seed 101, whether reset filtering,
  independent candidate/update initialization, or their interaction prevents
  Moss-like escape from the classical Neel basin.
- Archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Final size: 188 mm, editable SVG/PDF plus 600-dpi PNG/TIFF.
- Hero evidence: all four complete energy trajectories and trailing-10 means.
- Validation evidence: fresh checkpoint total/diagonal/off-diagonal energy,
  Neel concentration, support diversity, and reset attenuation.
- Controls: exact Arm-A/Moss initialization equivalence, parameter accounting,
  runtime, source hashes, and the fixed reset/initialization factor map.
- Statistics: one seed per arm; no confidence intervals, p-values, or
  inferential claims. Evaluation chunks are computational chunks, not repeats.
- Reviewer risk: one seed cannot establish robustness; reset-off arms allocate
  inactive reset tensors; Arm A must reproduce the Moss basin or the harness is
  invalid.
