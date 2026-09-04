# Figure contract

- Core conclusion: determine descriptively whether current-site XY conditioning
  lowers or raises option-5 training energy under the locked one-seed protocol.
- Figure archetype: quantitative grid.
- Target/output: scientific comparison figure in SVG, PDF, PNG, and 600-dpi TIFF.
- Backend: Python only.
- Final size: 7.2 inches wide.
- Hero evidence: raw and trailing-10 energy-per-site trajectories for the former
  option 5 and position-conditioned option 5.
- Supporting evidence: recorded total and post-trace step time.
- Statistics: one seed per arm; descriptive differences only, with no hypothesis
  test or across-seed confidence interval.
- Source data: the two complete 200-row training CSV files.
- Reviewer risk: the position input also changes fan-in and initialization, so
  this single comparison cannot isolate coordinate information from that change.
