# Figure QA

- Backend: Python/matplotlib only.
- Static source preflight: 14 pass, 0 warning, 0 failure under strict mode.
- Data completeness: four 500-row arm tables and one 2,000-row combined table;
  no plotted-row filtering or downsampling.
- Visual inspection: all five PNG previews checked after rendering; panel labels,
  legends, axes, annotations, and the classical Neel reference are visible and
  non-overlapping at final size.
- Vector editability: every SVG contains text elements; every PDF is a one-page
  vector export with TrueType font embedding requested.
- Raster export: every PNG/TIFF is 600 dpi; TIFF uses LZW compression.
- Statistical boundary: the Figure 1 bands are within-step Monte Carlo SEM, not
  independent-seed uncertainty; Figure 5 has no uncertainty bars because n=1.
- Image processing: none. All graphical elements are generated directly from
  the validated CSV rows.
