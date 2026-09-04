# Figure catalog

## Figure 01: energy comparison

- Files: `figures/figure-01-energy-comparison.svg|pdf|png|tiff`.
- Purpose: compare all 200 raw and trailing-10 energy observations plus endpoints.
- Sources: `dfd246fd0625da405568dd21eb78ac07051c31d4f30f957d1b1ebdaa287f1565` and `ac6526fbbd0738db18a13555e687123d146ec90e943c5386932d7ef2d2178a63`.
- Implication: identifies whether a multi-seed confirmation is warranted.
- Caveat: one run per model and no independent evaluation.

## Figure 02: time and parameter count

- Files: `figures/figure-02-time-and-parameters.svg|pdf|png|tiff`.
- Purpose: expose compute cost and verify approximate parameter matching.
- Key check: 49,908 versus 50,564 parameters.
- Caveat: timing is specific to one process per model on the same GPU type.
