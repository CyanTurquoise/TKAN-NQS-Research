# Figure catalog

## Figure 01: energy and total training time

- Files: `figures/figure-01-energy-and-total-time.svg|pdf|png|tiff`.
- Purpose: compare all 200 energy observations and total recorded training time.
- Source: `a74af770bf280253f475645864bfad2b52f0c9f1b5b6f4f6de8fa22c5ef14d7c` (chunked CSV) and
  `90f454f1fdeb5c1184e5363b7631bca053438bf9f268baf73bd2c9b2ea590f63` (full-batch CSV).
- Observation: use the curves for optimization behavior and the bars for wall-time
  scale; do not infer seed-level uncertainty.
- Implication: determines whether a multi-seed confirmation is justified.

## Figure 02: per-step timing

- Files: `figures/figure-02-step-time.svg|pdf|png|tiff`.
- Purpose: separate first-trace cost from steady-state update time.
- Observation: the log scale displays both the first compiled step and later steps.
- Caveat: timings are one process run per implementation on the same GPU model.
