# Figure contract

- Core conclusion: determine whether the candidate, update, or carried-state
  placement changes finite-budget performance after WavKAN parameter inflation
  is removed by per-output scale/translation sharing.
- Comparison design: one fresh original Moss H70 control (60,344 trainables)
  and three independent shared-WavKAN arms (60,484 each). Contrasts are direct
  to original, never cumulative.
- Archetype: quantitative grid with the complete energy trajectory as hero.
- Backend: Python/matplotlib only, using structural adaptation of the preceding
  component-sequence figure contract.
- Final width: 188 mm; editable SVG/PDF and 600-dpi PNG/TIFF.
- Hero evidence: all four complete, unfiltered 500-row energy-per-site
  trajectories, within-step Monte Carlo SEM, and trailing-10 means.
- Time and tail evidence: energy versus cumulative recorded seconds and an
  expanded steps 350--500 trailing-10 view.
- Runtime evidence: every step time, later-step median, and total recorded time.
- Budget evidence: exact trainable counts and delta from the 60,344-parameter
  control beside last-10 energy.
- Cross-sequence evidence: a supplementary full-versus-shared panel compares
  each variant's last-10 delta against the fresh Moss control from its own
  sequence, alongside the parameter reduction.
- Controls: H70 throughout, canonical retained-tensor hashes, identical shared
  scale/translation shapes, identical candidate/update Wav initialization,
  exact arm identity, complete checkpoints, and inactive chunking.
- Statistics: one independent seed per arm; no p-values or seed-level interval.
  Within-step SEM is sampling uncertainty for one optimizer state.
- Source data: all 2,000 training rows with no filtering or downsampling.
- Reviewer risks: shared WavKAN is a constrained derivative rather than the
  official per-edge parameterization; training rows are correlated; no fresh
  independent checkpoint evaluation is part of the initial comparison.
