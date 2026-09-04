# Quarantined adaptive-grid diagnostic

The first production attempt used pair-tied, orbit-closed grid updates at steps
1, 6, 11, ..., 46. The fresh option-5 seed-101 control completed normally and is
retained in the quarantined result tree. The drop-in Z2-EKAN arm remained finite
through step 6, including its second refit. Step 7 then returned non-finite
energy, loss, and log probability. At the next scheduled refit, TensorFlow's SVD
reported `Got info = 28`, because the activation matrix already contained
non-finite values.

Evidence:

- quarantined log: `results/failed_adaptive_grid_ekan_z2_option05_l10_h128_s100_t200_seed101_20260824/dropin_z2_ekan/seed_101/run.log`;
- step 6 grid-refit time: `3.5065052542 s`;
- step 7: all reported optimization metrics were `NaN`;
- no retry, resume, regularization, or replacement result was written.

Decision: adaptive pseudoinverse grid refitting is not part of the performance
comparison. The TensorFlow port and both official/corrected update paths remain
covered by unit and cross-framework tests, while the NQS comparison uses fixed
uniform grids so the measured outcome is not a grid-refit failure.
