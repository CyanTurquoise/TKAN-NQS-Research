# Seven-option TKAN_NQS experiment summary

All seven requested L10, H128, 100-sample, 200-step, learning-rate `5e-4`,
seed-101 experiments completed strictly one by one. Every option has a 200-row
training CSV, TensorFlow checkpoint, result JSON, and energy-versus-training-step
figure in PNG, SVG, PDF, and TIFF.

The one-seed leader is `option_05_wide_sine`: final/best energy per site
`-0.58182076`, trailing-10 mean `-0.56447290`, and 2,964.31 seconds of recorded
training. The strongest findings are that branch-state width is essential and
that the shallow Sine branch package is both more effective and much faster than
the matched-width spline package. A Sine phase head alone gives only a small late
gain; the hybrid adds no benefit; deeper Sine branches optimize too slowly.

See:

- `analysis-output/numeric-summary.csv` for exact metrics;
- `analysis-output/analysis-report.md` for the descriptive one-seed analysis;
- `analysis-output/diagnosis-and-next-approaches.md` for causal boundaries and
  literature-grounded next experiments;
- `analysis-output/figure-catalog.md` for figure provenance.

No final evaluation was run. No old source file was modified by this experiment.
