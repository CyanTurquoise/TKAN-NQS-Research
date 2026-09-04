# Figure QA

- Reuse level: structural adaptation of the prior energy/timing plot family.
- Mapping: `step` to x; `energy_per_site` to y; `energy_std_per_site/sqrt(100)` to within-step SEM; `step_seconds` to timing.
- Inclusion: 500 of 500 rows for each model; no filtering or downsampling.
- Transformations: ten-step moving arithmetic mean for display; positive-guarded log axis for per-step time.
- Interpretation: one seed per model; rows are correlated optimizer states; no inferential comparison.
- Outputs: SVG, PDF, 600 dpi PNG, and 600 dpi compressed TIFF.
- Static plotting-source preflight: 14 pass, 0 warn, 0 fail.
- Final-size raster inspection: no clipping, overlap, or unreadable labels found in the four figures.
- Vector inspection: SVG labels remain text; PDF font embedding was checked separately.
