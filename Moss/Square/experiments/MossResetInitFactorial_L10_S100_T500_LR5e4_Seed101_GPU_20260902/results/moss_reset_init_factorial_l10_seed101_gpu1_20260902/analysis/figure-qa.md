# Figure and artifact QA

- Backend: Python/matplotlib exclusively.
- Strict plotting-source preflight: 14 pass, 0 warning, 0 failure.
- Training data: four complete 500-row trajectories; 2,000 combined rows; no
  filtering or downsampling.
- Evaluation data: 2,000 fresh samples per checkpoint; 8,000 total. Evaluation
  chunks are computational batches, not independent replicates.
- Energy integrity: stored diagonal plus off-diagonal local energy equals stored
  total local energy within float32 tolerance for every sample.
- Visual QA: all six PNG previews inspected at final size; labels, legends,
  annotations, and panel boundaries are readable without overlap.
- Exports: every figure has editable SVG/PDF plus 600-dpi PNG/TIFF; TIFF uses
  LZW compression.
- Statistics: one training seed per arm; no p-values or seed-level confidence
  intervals. Error bars in the interaction plot are sample-level Monte Carlo
  standard errors for fixed checkpoints.
- Image processing: none; all marks are generated directly from validated CSV,
  JSON, and local-energy arrays.
