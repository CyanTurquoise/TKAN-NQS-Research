# Figure catalog

## Figure 01 — Requested model energy

- Purpose: compare the four user-requested models under their matched runs.
- Data: raw 500-row training CSVs; thin lines are raw batches and thick lines are trailing 20-step means.
- Observation: Moss separates clearly; B-spline collapses near -0.5; SineKAN and LayerNorm EKAN remain near -0.575.
- Implication: the gap is architectural/optimization-related, not a Hamiltonian convention mismatch.
- Caveat: no uncertainty ribbon because n=1; time rows are correlated.

## Figure 02 — Winner-chain energy

- Purpose: show which isolated mechanisms actually close the gap.
- Observation: vertical hidden helps modestly; KAN context/candidate routing helps further; direction-specific upper spin and periodic vertical closure provide the largest structural jumps; 0.12x initialization gives the closest endpoint.
- Implication: preserve the winner chain and stop failed branches.
- Caveat: exploratory selection and one seed.

## Figure 03 — Top bare endpoints

- Purpose: compare the best 20 bare arms exactly on the preregistered last-10 metric.
- Observation: no tested TKAN point crosses the Moss reference line.
- Implication: stage 1 remains incomplete.
- Caveat: dots are runs, not means; there are no valid error bars.

## Figure 04 — Entropy proxy

- Purpose: distinguish mode collapse from a broad but inaccurate state.
- Observation: B-spline collapses to very low entropy; successful TKAN variants recover an entropy proxy near Moss.
- Implication: spline collapse and the residual best-model gap require different explanations.

## Figure 05 — Checkpoint mechanism

- Purpose: decompose self-sampled energy and flip diagnostics across the causal winner path.
- Observation: upper-spin/periodic/initialization changes restore off-diagonal energy and amplitude ratios; final TKAN phase error is below Moss in this diagnostic.
- Implication: generic phase-head expansion is not the next priority.
- Caveat: 100 self-sampled configurations per checkpoint, not a shared independent test distribution.
