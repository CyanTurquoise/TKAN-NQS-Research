# Figure QA

- Backend: Python/matplotlib exclusively.
- Source rows: 200 former + 200 position-conditioned = 400; no exclusions.
- Main smoothing: trailing-10 arithmetic mean over contiguous rows; raw rows retained.
- Uncertainty: no bands or inferential markers because `n=1` seed per arm.
- Colors: Okabe-Ito blue/orange plus distinct dashed/solid line styles.
- Exports: SVG and PDF vector; PNG 300 dpi; TIFF 600 dpi with LZW compression.
- Export count: 8 nonempty files.
- Editable text: SVG text preserved; PDF TrueType embedding requested.
- Main caveat: separate-run timing and changed input fan-in.
