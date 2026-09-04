# Figure contract

Core conclusion: determine whether the seed-101 component ranking persists for
three newly drawn seeds, while showing separately whether additional original-
Moss updates change its endpoint.

Figure archetype: quantitative grid with seed-specific hero trajectories and
aggregate robustness panels.

Backend: Python/matplotlib exclusively, following the saved user preference.

Target output: 188 mm wide, editable SVG/PDF, and 600-dpi PNG/TIFF.

## Seed-specific panel map

1. Energy versus actual optimizer step for all four arms; WavKAN curves end at
   500 and original Moss continues to 2,000.
2. The same complete trajectories versus cumulative recorded time.
3. Matched 1--500 prefix plus endpoint-relative stability tails, with unequal
   endpoints stated in-panel.
4. Per-step and total recorded runtime.
5. Parameter counts and last-10 outcomes: all models at step 500 plus a separate
   original-Moss step-2,000 marker.

## Aggregate panel map

1. Seed-mean trailing-10 trajectories with sample-SD bands: matched 500-step
   prefix and original-Moss extension.
2. Mean plus sample SD for matched-step and requested-endpoint outcomes.
3. Every paired seed difference for candidate, update, and carry replacements.

## Evidence and integrity

- Hero evidence: all unfiltered energy rows for each seed and arm.
- Robustness: paired seed outcomes at the shared 500-step boundary.
- Additional requested evidence: original-Moss rows 501--2,000.
- Per-step bands: Monte Carlo SEM from 100 samples, not seed uncertainty.
- Aggregate bands/error bars: sample SD over the three independent seeds.
- Classical `E/N=-0.25` is a product-state reference, not the quantum target.
- No row exclusion, smoothing beyond a declared trailing-10 mean, or simulated
  production values.

Reviewer risks: the requested endpoints have unequal optimization budgets;
`n=3` is too small for strong inferential claims; training rows are correlated;
there is no independent checkpoint evaluation; and external GPU contention can
invalidate runtime ranking even when energy trajectories remain valid.

Template reuse: structural adaptation of the preceding J1-J2 plotting workflow.
Field meanings and Hamiltonian are unchanged; seed and arm nesting plus unequal
step endpoints are represented explicitly rather than forced into the prior
single-seed schema.
