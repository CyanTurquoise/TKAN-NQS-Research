# Figure catalog

## Energy per site versus training step, three seeds

- Files: `figures/energy-per-site-vs-training-step-three-seeds.png`, `.pdf`, `.svg`.
- Data: all 1500 rows from seeds 101, 102, 103; no filtering or downsampling.
- Colored lines: individual seed trajectories; black line: three-seed mean.
- Gray band: ±1 sample SD across the three seeds at each optimizer step.

## Step time versus training step, three seeds

- Files: `figures/step-time-vs-training-step-three-seeds.png`, `.pdf`, `.svg`.
- Logarithmic y-axis; each first step includes TensorFlow graph tracing.
- Subsequent steps represent recurring CUDA training cost on one RTX 4090 D.
