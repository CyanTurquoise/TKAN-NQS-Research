# Figure and analysis QA

- Core conclusion: determine whether compatible untrained Moss initialization
  changes finite-budget SineGRU basin escape.
- Figure archetype: quantitative grid with energy trajectory as hero evidence.
- Backend: Python/matplotlib exclusively.
- Final width: 7.2 inches, double-column style.
- Source rows: 2000 training rows and
  8000 fresh samples.
- Exclusions/downsampling: none.
- Smoothing: 10-step arithmetic moving mean for visualization only; raw rows
  remain shown.
- Error bars: sample-level MC SE for fixed checkpoints, not seed uncertainty.
- Vector text: editable SVG and TrueType PDF.
- Raster exports: PNG and TIFF at 600 dpi.
- Evaluation history: the first full-batch evaluation directories are retained
  as evaluation_pre_stable_entropy. Current evaluation directories rerun the
  same checkpoints, seed, and full batch using the mathematically equivalent
  log-softmax entropy expression; no clamp or replacement value is used.
- Reviewer risk: only one independent training seed; no significance claim.
