# Figure contract

- Core conclusion: determine which single periodic-Moss affine map—candidate
  `W`, update-gate `Wg`, or carried-state `Wmerge`—changes the finite-budget
  energy trajectory when that map alone is replaced by WavKAN.
- Comparison design: one fresh original Moss H70 control and three independent
  replacement arms. The replacements are not cumulative and every contrast is
  computed directly against original Moss.
- Figure archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Final width: 188 mm, with editable SVG/PDF and 600-dpi PNG/TIFF.
- Hero evidence: all four complete, unfiltered 500-row energy-per-site
  trajectories, within-step Monte Carlo SEM, and trailing-10 means versus
  optimizer update.
- Time evidence: the same trajectories versus cumulative recorded training
  seconds, including first-step graph tracing.
- Tail evidence: an expanded steps 350--500 trailing-10 comparison.
- Runtime evidence: every per-step time, later-step median, and total recorded
  training time.
- Budget evidence: exact trainable parameter counts beside last-10 energy.
- Controls: matched H70 protocol, fresh-process execution on one visible GPU,
  verified source hashes, exact arm identity/order, complete-row and checkpoint
  checks, and exact preservation of all unmentioned Moss tensor paths.
- Statistics: one independent training seed per arm; no p-values or seed-level
  confidence intervals. Within-step SEM is sampling uncertainty for one
  optimizer state, not training-seed uncertainty.
- Source data: all 2,000 unfiltered training rows, four `protocol.json` files,
  four `result.json` files, source manifests, and checkpoints.
- Reviewer risks: WavKAN arms are not parameter matched to affine Moss;
  training rows are correlated; the first step includes tracing; and there is
  no independent post-checkpoint evaluation in the initial analysis.
