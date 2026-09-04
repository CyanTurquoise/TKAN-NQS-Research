# Figure QA

## Evidence contract

- Question: under the locked J1-J2 (`J2/J1=0.5`) VMC protocol, which single
  near-parameter-matched shared-WavKAN replacement changes Moss performance?
- Primary evidence: all 500 unfiltered training rows from each of four arms;
  2,000 rows total.
- Primary outcome: trailing-10 energy per site, with full trajectories and
  trailing-50 summaries retained as supporting evidence.
- Within-step bands are Monte Carlo standard errors from 100 samples. They are
  not between-seed confidence intervals.
- The `E/N=-0.25` line is a classical product-state reference, not the quantum
  ground-state target.
- One seed and no independent post-checkpoint evaluation: the figures support
  a descriptive finite-budget comparison only.

## Integrity checks

- Source, protocol, initialization, checkpoint, and row-count audits passed.
- Every plotted numeric value is finite; no row was excluded or repaired.
- The main analysis validator reported 13 passes and one static-parser warning.
- The summary rerender validator reported 12 passes and two static-parser
  warnings. Manual inspection confirmed that the requested 188 mm physical
  width and the log-axis guard are present.
- Visual inspection passed for line separation, labels, legends, reference
  line semantics, tail-panel readability, and parameter-count annotations.
- Figure 4 marks the resumed update arm with `//` hatching and the externally
  contended carry arm with `xx` hatching; its caption-level note prevents the
  raw bars from being read as a clean speed ranking.

## Export checks

All five figures are available as SVG, PDF, PNG, and TIFF. The TIFF files were
opened after export and verified at 600 x 600 dpi. The hero PDF is one page at
541.313 x 310.800 pt (188 x 107.95 mm), and its DejaVu Sans fonts are embedded.
The editable vector files and raster exports encode the same data.

## Interpretation

The candidate `W` replacement has the only large, sustained downward shift in
energy. The update `Wg` and carry `Wmerge` outcomes remain close to original
Moss. Because there is only one seed, the plot does not claim statistical
significance, generalization across seeds, or a verified quantum ground-state
energy.
