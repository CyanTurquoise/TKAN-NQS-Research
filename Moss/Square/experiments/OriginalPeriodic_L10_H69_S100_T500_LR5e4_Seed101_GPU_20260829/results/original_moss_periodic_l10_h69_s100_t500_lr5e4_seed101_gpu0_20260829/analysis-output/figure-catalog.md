# Figure catalog

## Energy per site versus training step

- Files: `figures/energy-per-site-vs-training-step.png`, `.pdf`, `.svg`.
- Data: all 500 rows in `training.csv`, without filtering or downsampling.
- Raw pale line: per-update sampled energy; orange line: 10-step moving mean.
- Ribbon: within-step local-energy SEM from 100 samples, not between-seed uncertainty.
- Final E/N: -0.48842274; last-10 mean E/N: -0.48759135.

## Step time versus training step

- Files: `figures/step-time-vs-training-step.png`, `.pdf`, `.svg`.
- First step includes TensorFlow tracing; later steps are recurring CUDA update cost.
- First step: 16.717 s; median later step: 0.052 s.
