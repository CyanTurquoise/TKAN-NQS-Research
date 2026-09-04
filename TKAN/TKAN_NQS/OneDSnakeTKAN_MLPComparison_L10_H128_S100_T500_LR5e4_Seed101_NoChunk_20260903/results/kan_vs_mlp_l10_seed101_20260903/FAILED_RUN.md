# Pre-training launch failure

The initial `native_kan` launch stopped before `protocol.json`, `training.csv`,
or any optimizer update because the experiment runner resolved the workspace
root one directory too high while hashing source files. The partial directory
contains only the pre-training initialization record and is not an experiment
result.

The path was corrected and covered by a provenance-path test. Completed runs use
the separate `kan_vs_mlp_l10_seed101_20260903_v2` root.
