# Figure catalog

## Figure 1: Energy versus training step

- Purpose: compare basin trajectories under the four paired initialization
  settings.
- Data: every training row; faint raw rows plus a 10-step moving mean.
- Observation: identify which arms cross and remain below the classical
  -0.5/site basin.
- Interpretation: descriptive seed-101 optimization behavior.
- Decision impact: selects arms for paired-seed replication.

## Figure 2: Energy versus recorded training time

- Purpose: show that any energy difference is not an artifact of unequal
  update counts and expose runtime differences.
- Data: every training row and synchronized step timing.
- Interpretation: time-budget view of the same finite training trajectories.

## Figure 3: Factorial interaction

- Purpose: localize recurrent-path, head, and interaction effects.
- Data: fresh checkpoint energy with sample-level MC SE and exact-Neel
  fraction from 2,000 samples per arm.
- Interpretation: nonparallel lines indicate a descriptive interaction within
  seed 101, not an inferential interaction test.

## Figure 4: Energy components and support

- Purpose: distinguish diagonal Neel energy from off-diagonal quantum
  contribution and sampling diversity.
- Data: all 2,000 fresh samples per arm.
- Arm code: recurrent/head initialization; N is native and M is Moss.
- Interpretation: escape requires distributed support and substantial
  off-diagonal energy together.

## Figure 5: Conditional-support mechanism

- Purpose: connect probability saturation to Hamiltonian-connected amplitude
  ratios.
- Data: all conditional logits and opposite-bond ratios from fresh samples.
- Arm code: recurrent/head initialization; N is native and M is Moss.
- Interpretation: tests whether an initialization changes support geometry.

## Figure 6: Training time

- Purpose: record tracing and recurring update cost for reproducibility.
- Data: every synchronized per-step duration.
- Interpretation: computational diagnostic only.

All figures are exported as editable SVG/PDF and 600-dpi PNG/TIFF.
