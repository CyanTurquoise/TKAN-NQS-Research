# Figure QA

- Reuse level: exact structural reuse of the matched training-curve record format.
- Mapping: `step` to x; `energy_per_site` to y; `energy_std_per_site/sqrt(100)` to within-step SEM; `step_seconds` to timing.
- Inclusion: 500 of 500 rows; no filtering or downsampling.
- Transformations: ten-step moving arithmetic mean for display; positive-guarded log axis for timing.
- Interpretation: one seed and correlated optimizer states; no inferential comparison.
- Outputs: SVG, PDF, 600 dpi PNG, and 600 dpi compressed TIFF.
- Static plotting-source preflight: 14 pass, 0 warn, 0 fail.
- Final-size raster inspection: no clipping, overlap, or unreadable labels found.
- Vector inspection: SVG labels remain text; PDF font embedding was checked separately.
