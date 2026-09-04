# Figure QA

## Contract

- Core conclusion: under a near-Moss parameter budget, shared candidate and
  update WavKAN retain lower trailing training energy, whereas shared carry
  WavKAN does not; parameter sharing removes the earlier large count confound
  but not the runtime cost.
- Evidence chain: Figure 1 shows complete trajectories; Figure 2 shows
  time-to-energy; Figure 3 resolves the late tail; Figure 4 records runtime;
  Figure 5 verifies the matched budget; Figure 6 directly contrasts full
  per-edge and shared WavKAN effects using each sequence's own Moss control.
- Archetype: quantitative grid with Figure 1 as the hero panel.
- Backend: Python/matplotlib exclusively.
- Adaptation: structural adaptation of the preceding component-sequence plots.

## Data integrity and statistics

- Shared-sequence source rows: all 2,000 rows, 500 from each arm.
- Excluded or downsampled rows: none.
- Samples per training row: 100; bonds per local-energy call: 200.
- Error bands: within-row local-energy standard deviation divided by sqrt(100).
- Independent training seeds per arm: one (`seed=101`).
- Training rows are correlated optimizer states and are not replicates.
- No inferential test or seed-level confidence interval is reported.
- No independent post-checkpoint evaluation is represented.
- The full-versus-shared panel uses each variant's delta from the separately run
  fresh Moss control in its own sequence, avoiding attribution of control-run
  stochastic differences to parameter sharing.

## Automated and rendered checks

- Main analyzer: 13 PASS, 1 WARN, 0 FAIL.
- Full-versus-shared renderer: 13 PASS, 1 WARN, 0 FAIL.
- Summary re-renderer: 12 PASS, 2 WARN, 0 FAIL. Manual source inspection
  confirms the flagged log-axis input guard requires all step times to be
  positive before plotting.
- The common static-width warning is a parser limitation: every renderer sets
  `FIGURE_WIDTH_INCHES = 188 / 25.4` and uses it for the final width.
- Initial visual QA found overlapping long category labels in Figures 4--5.
  They were re-rendered with compact labels; final inspection found no clipped
  or overlapping labels, legends, annotations, or panel markers.
- SVG files retain text elements and PDF fonts are embedded CID TrueType.
- Every TIFF is 600 dpi. Figures 1--2 are 4510 x 2589 pixels; Figures 3--6 are
  4510 x 2169 pixels.

## Remaining reviewer risks

- Shared WavKAN is a constrained derivative, not the official fully per-edge
  scale/translation parameterization.
- The shared arms have 60,484 parameters versus 60,344 for Moss: a residual
  140-parameter (0.232%) difference.
- Results use one training seed and no independent checkpoint evaluation.
- Sharing does not remove edgewise Morlet evaluation, so shared arms remain
  about 40 times slower in total recorded training time than the fresh control.
