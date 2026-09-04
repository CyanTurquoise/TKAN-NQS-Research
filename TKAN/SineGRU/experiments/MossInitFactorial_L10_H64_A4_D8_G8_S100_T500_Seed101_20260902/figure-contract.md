# Figure contract

- Core conclusion: determine whether replacing native SineGRU compatible-path
  initialization with a fresh untrained Moss H64 initialization changes basin
  escape under the locked seed-101 budget.
- Figure archetype: quantitative grid.
- Target output: auditable scientific experiment record.
- Backend: Python with matplotlib only.
- Final size: 7.2-inch double-column figures.
- Hero evidence: complete energy trajectories and fresh checkpoint energy.
- Validation evidence: diagonal/off-diagonal decomposition, exact-Neel
  fraction, unique support, conditional saturation, and connected ratios.
- Controls: native/native, recurrent-only, head-only, and full compatible Moss
  initialization.
- Statistics: sample-level Monte Carlo SE for fixed checkpoints; no
  between-seed inference because there is one training seed per arm.
- Source data: all 2,000 training rows and 8,000 fresh evaluation samples,
  evaluated as one full batch per model.
- Exclusions: none.
- Reviewer risk: a one-seed factorial can identify a controlled effect within
  seed 101 but cannot establish seed robustness.
