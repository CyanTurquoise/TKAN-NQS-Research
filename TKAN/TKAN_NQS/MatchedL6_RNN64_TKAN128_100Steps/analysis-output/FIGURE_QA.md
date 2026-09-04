# Figure QA

- Backend: Python/matplotlib exclusively.
- Archetype: quantitative training-curve comparison with one supporting change
  plot.
- Final exported SVG width: approximately 183.1 mm, within a conventional
  double-column figure width.
- Source observations: 100 RNN updates and 100 TKAN updates; none excluded.
- Metric: on-policy mean Heisenberg local energy per site; lower is better.
- Center statistic: mean of 100 samples within each update.
- Ribbon: within-update Monte Carlo standard error, TensorFlow population
  `std/sqrt(100)`.
- Seeds: one per model; no inferential test or architecture-level uncertainty is
  claimed.
- Rolling curve: trailing ten-step mean; every raw observation remains visible.
- Parameter counts: 50,564 RNN and 52,438 TKAN.
- Static source preflight: 14 pass, 0 warning, 0 failure under strict mode.
- Exports: editable SVG, PDF, 600-dpi TIFF, and PNG for both figures.
- Visual inspection: labels, legends, curves, ribbons, and zero references are
  readable without overlap at final rendered size.
- Integrity: no missing-data removal, selective smoothing, interpolation, or
  manual point adjustment.
- Reviewer risk: sequential points are correlated and one seed cannot establish
  general model superiority.
