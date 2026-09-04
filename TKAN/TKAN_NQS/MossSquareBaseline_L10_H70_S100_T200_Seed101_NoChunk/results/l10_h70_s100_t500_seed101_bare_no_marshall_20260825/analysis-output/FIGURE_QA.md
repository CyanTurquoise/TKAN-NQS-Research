# Figure QA

## Contract

- Core conclusion: in this single-seed 500-step diagnostic, the sampled energy per site decreases and then flattens under the bare no-Marshall Moss training protocol.
- Archetype: one quantitative hero curve, with a separate timing quality-control curve.
- Backend: Python with matplotlib only.
- Source data: all 500 rows of `training.csv`.

## Field mapping and transformations

- `step` -> horizontal training-step coordinate.
- `energy_per_site` -> per-step energy curve.
- `energy_std_per_site / sqrt(100)` -> within-step Monte Carlo SEM ribbon; this is not seed uncertainty.
- Ten-row arithmetic moving mean -> visual trend line only.
- `step_seconds` -> timing curve on a log axis after an explicit positive-value check.
- Rows excluded or downsampled: none (500 of 500 used).

## Export and visual checks

- Energy figure: 177.8 mm nominal width; SVG, PDF, 600 dpi PNG, and 600 dpi TIFF.
- Timing figure: 177.8 mm nominal width; SVG, PDF, 600 dpi PNG, and 600 dpi TIFF.
- Static source preflight: 14 pass, 0 warn, 0 fail.
- SVG text remains editable and the PDF embeds a TrueType font.
- Final-size raster inspection found no clipping, overlap, or unreadable labels.

## Interpretation limits

- There is one seed, so no seed-level uncertainty or architecture-ranking claim is supported.
- Optimizer-step rows are sequential and correlated.
- Row 500 samples the state after 499 updates; the checkpoint is saved after update 500 and was not independently evaluated.
- The native complex phase head is enabled, while Marshall sign, U(1), C4v, and spin-parity constraints are disabled.
