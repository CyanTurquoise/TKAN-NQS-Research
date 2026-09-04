# Moss-interface normal-GRU/reset sequence: validated result

## Outcome

Under the locked L=10, 100-sample, 500-update, seed-101 protocol, only the
original Moss cell escaped substantially below the classical Neel reference.
Its last-10 mean was **-0.6528587494 per site**.
The conventional GRU remained near the classical basin at both H=70
(-0.4937936401) and near-budget H=91
(-0.4953573341). Adding the reset-only SineKAN
correction at H=91 produced -0.4952920570.

This finite-budget result does **not** support the hypothesis that restoring a
conventional reset gate is sufficient to alleviate the concentration. It also
does not isolate the reset gate by itself: the normal-GRU adaptation compresses
the four directional hidden states into one merged state before all gates, so it
changes the directional recurrence as well as adding reset dynamics.

## Validated numerical summary

| Arm | Parameters | Final E/N | Best sampled E/N | Last-10 E/N | Last-50 E/N | Recorded time (s) | Steady median (s/step) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original Moss (H=70) | 60,344 | -0.6504051971 | -0.6595985413 | -0.6528587494 | -0.6546541092 | 43.289 | 0.0523 |
| Normal GRU (H=70) | 36,474 | -0.4951637650 | -0.4963673019 | -0.4937936401 | -0.4933192970 | 49.685 | 0.0616 |
| Normal GRU (H=91) | 60,792 | -0.4962454987 | -0.4971451569 | -0.4953573341 | -0.4947420517 | 53.418 | 0.0685 |
| Sine-reset GRU (H=91) | 66,072 | -0.4959524536 | -0.4971620178 | -0.4952920570 | -0.4948657433 | 138.044 | 0.1404 |


## Interpretation boundary

- The original Moss and H=91 normal GRU are nearly parameter matched:
  +448 parameters
  (+0.742%).
- H=70 normal GRU is a same-width comparison but has
  39.56% fewer
  parameters, so topology and capacity are confounded there.
- The Sine-reset arm adds
  5,280 trainable parameters over
  the H=91 GRU. Its final reset projection norm is
  1.233082, confirming that the zero-start correction
  did become active during training.
- Each arm has one independent seed. Training rows are correlated optimizer
  iterates; the last-50 standard deviation is not a confidence interval.
- Best rows and isolated sub--0.5 rows are Monte Carlo training estimates, not
  independently validated ground-state energies. No fresh post-checkpoint
  evaluation was performed.
- Row k is sampled before update k; the final checkpoint is one update newer than
  the final plotted energy row. First-step timing includes TensorFlow tracing.

## Artifacts

The analysis directory contains the combined 2,000-row source table, numerical
summaries, pairwise comparison scopes, protocol/source verification manifest,
five figure families, and vector plus 600-dpi raster exports.
