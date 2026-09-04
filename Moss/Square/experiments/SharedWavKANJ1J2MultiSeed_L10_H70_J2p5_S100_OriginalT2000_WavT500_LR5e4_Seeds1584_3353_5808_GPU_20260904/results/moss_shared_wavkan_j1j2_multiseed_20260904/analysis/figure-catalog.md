# Figure catalog

Each `seeds/seed_<seed>/figures/` directory contains five seed-specific figures:
energy versus step, energy versus time, matched prefix plus endpoint tail,
runtime, and parameter budget plus outcome. Each is exported as SVG, PDF,
600-dpi PNG, and 600-dpi TIFF.

The root `figures/` directory contains three aggregate figures: seed-mean
trajectories, mean outcomes with seed SD, and paired per-seed differences.
No training row is filtered. Endpoint-relative tail curves preserve each arm's
actual endpoint and are labeled with the unequal step budgets.
