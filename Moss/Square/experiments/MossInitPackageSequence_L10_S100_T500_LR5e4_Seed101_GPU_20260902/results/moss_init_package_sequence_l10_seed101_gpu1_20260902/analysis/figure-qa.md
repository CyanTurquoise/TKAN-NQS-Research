# Figure and artifact QA

- Backend: Python/matplotlib exclusively.
- Strict source preflight: 14 pass, 0 warning, 0 failure.
- Training data: four complete 500-row trajectories; 2,000 combined rows; no
  filtering or downsampling.
- Evaluation data: 2,000 fresh samples per checkpoint and 8,000 total; chunks
  of 100 are computational batches, not independent replicates.
- Energy integrity: diagonal plus off-diagonal local energy equals total local
  energy within float32 tolerance for every saved evaluation sample.
- Initialization integrity: S0 exactly matches factorial D at initialization;
  adjacent-stage tensor hashes change only in the declared groups. S1 head
  biases remain unchanged zeros even though the head group is replaced.
- Visual QA: all six PNG previews inspected at final size; axes, annotations,
  legends, panel labels, and sequence-stage labels are readable.
- Exports: editable SVG/PDF and 600-dpi PNG/TIFF for every figure; TIFF uses LZW
  compression.
- Statistical boundary: one training seed; no p-values or seed-level intervals.
  Error bars quantify fresh checkpoint Monte Carlo uncertainty only.
- Image processing: none; plots are generated directly from validated source
  tables and local-energy arrays.
