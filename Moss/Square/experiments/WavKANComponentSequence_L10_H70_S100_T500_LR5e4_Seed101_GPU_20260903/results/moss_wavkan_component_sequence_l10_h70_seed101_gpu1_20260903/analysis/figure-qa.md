# Figure QA

## Contract

- Core conclusion: under the locked one-seed finite budget, all three isolated
  WavKAN placements lower the trailing training energy relative to original
  Moss, with the candidate replacement showing the largest last-10 reduction
  and every replacement imposing a large runtime cost.
- Evidence chain: Figure 1 shows the complete trajectories; Figure 2 exposes
  time-to-energy; Figure 3 resolves the late tail; Figure 4 quantifies runtime;
  Figure 5 shows the parameter-count and last-10-energy tradeoff.
- Archetype: quantitative grid with Figure 1 as the hero panel.
- Backend: Python/matplotlib exclusively.
- Adaptation level: structural adaptation of the preceding Moss sequence plot
  contract; category labels and direct-to-original comparisons were remapped,
  while the energy, uncertainty, timing, and tail definitions were retained.

## Data integrity and statistics

- Source rows: all 2,000 training rows, 500 from each of four arms.
- Excluded or downsampled rows: none.
- Training samples per row: 100; bonds per local-energy call: 200.
- Error band: within-row local-energy standard deviation divided by sqrt(100).
- Independent training seeds per arm: one (`seed=101`).
- Training rows are correlated optimizer iterates and are not replicates.
- No p-values or seed-level confidence intervals are reported.
- No independent post-checkpoint evaluation is represented in these figures.

## Automated and rendered checks

- Source validator: 13 PASS, 1 WARN, 0 FAIL.
- The sole warning stated that no static final width was detected. Manual source
  inspection confirms `FIGURE_WIDTH_INCHES = 188 / 25.4`, and every figure uses
  that width.
- SVG files retain text elements; PDF fonts are embedded CID TrueType fonts.
- Every TIFF is 600 dpi. Figures 1--2 are 4510 x 2589 pixels and Figures 3--5
  are 4510 x 2169 pixels.
- Visual inspection at rendered final aspect ratio found no clipped axis label,
  legend, annotation, or panel marker. Colors remain distinguishable by hue and
  relative lightness, and the dashed Neel reference supplies a non-color cue.

## Remaining reviewer risks

- WavKAN arms contain 1.65--1.67 times the trainable parameters of original
  Moss, so placement is isolated but capacity is not.
- The conclusion is descriptive for one seed and 500 updates.
- The time-axis figure necessarily compresses the original Moss curve because
  the WavKAN arms are approximately 28--30 times slower in total recorded time.
