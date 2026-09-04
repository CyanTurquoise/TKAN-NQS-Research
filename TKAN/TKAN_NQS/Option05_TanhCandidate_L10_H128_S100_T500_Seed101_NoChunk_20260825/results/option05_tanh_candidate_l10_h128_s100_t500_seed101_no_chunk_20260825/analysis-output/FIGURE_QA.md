# Figure QA

- Reuse level: structural adaptation of the locked energy/timing record format.
- Field mapping: `step` to x; `energy_per_site` to y; `energy_std_per_site/sqrt(100)` to within-step SEM; negative `mean_log_probability` to sampled entropy proxy; `step_seconds` to timing.
- Inclusion: 500 of 500 rows per model; no filtering or downsampling.
- Transformations: ten-step moving arithmetic mean for display only.
- Interpretation: descriptive one-seed screening; no inferential model ranking.
- Outputs: SVG, PDF, 600 dpi PNG, and 600 dpi compressed TIFF.
- Static plotting-source preflight: 14 pass, 0 warn, 0 fail.
- Final-size raster inspection: no clipping, overlap, or unreadable labels found.
- Vector inspection: SVG labels remain text; PDF font embedding was checked separately.
