# Option-5 rank-4 vertical-gate ablation

This arm tests a direction-specific low-rank vertical hidden transformation after
the fixed hidden shortcut improved Option 5 and a diagonal scale did not. It adds
exactly 2,048 parameters, for 59,876 total versus Moss's 60,344.

All remaining L10/H128/S100/T500/Adam-5e-4/seed101/full-batch/no-Marshall/
no-symmetry/no-chunk settings and model paths remain unchanged. Stage 1 requires
last-10 energy below `-0.6533686981`.
