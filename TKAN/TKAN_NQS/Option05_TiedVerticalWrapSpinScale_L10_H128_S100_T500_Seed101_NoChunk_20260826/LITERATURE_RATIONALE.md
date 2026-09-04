# Literature rationale: tied vertical-wrap spin maps

The independent first-row wrap-spin path improved the periodic model. A trained
kernel audit then found that four of five wrap maps closely align with the
ordinary upper-spin maps (cosines 0.83-0.94), suggesting a shared vertical-axis
representation with branchwise strength is a better regularizer.

This arm reuses each upper-spin `2 -> 4` map for the first-row wrap spin and adds
one scale per branch. Scales initialize at 1, while the shared maps initialize at
zero, so the complete initial wavefunction matches the row-turn winner. It has
60,435 parameters. The weight tying is result-driven and consistent with a shared
vertical direction, but is not prescribed by TKAN or Moss.
