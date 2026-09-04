# Figure contract

## Core conclusion

Each option-specific figure records the complete 200-row energy-per-site trajectory produced by one locked seed-101 training run; it does not establish a general ranking among architectures.

## Evidence chain

- The raw line includes every recorded `energy_per_site` value at steps 1–200.
- The optional trailing-10-row mean shows short-window trajectory direction without replacing or hiding the raw observations.
- The optional band reports `energy_std_per_site / sqrt(100)` and is labeled as within-update Monte Carlo SEM, not across-seed uncertainty.
- No historical, exact, literature, or former-model benchmark is added.

## Archetype and role

- Archetype: single-panel quantitative validation figure.
- Manuscript role: optimization-dynamics record for one structural option.
- Comparison unit: one completed seeded run; training rows are temporally dependent observations.

## Backend and export contract

- Backend: Python with matplotlib only.
- Final width: 183 mm; target height: 105 mm.
- Exports: editable SVG, editable-text PDF, 600-dpi TIFF, and 300-dpi PNG preview.
- Source data: the option's unmodified eight-column `training.csv`.
- Plot metadata and QA: `figure_metadata.json` and `FIGURE_QA.md` beside the exports.

## Integrity and reviewer-risk checks

- Require exactly 200 finite rows with ordered steps 1–200.
- Require matching protocol, result summary, and non-empty TensorFlow checkpoint files before plotting.
- Do not omit, winsorize, interpolate, or smooth away raw rows.
- Do not interpret the trailing-10 SD as replicate variability.
- Do not interpret the within-update Monte Carlo SEM as a cross-run confidence interval.
- Do not claim convergence, ground-state accuracy, statistical significance, or architecture-wide improvement from one seed.
