# Matched B-spline versus SineKAN TKAN-NQS test

This isolated experiment imports the existing TKAN-NQS option sources without
modifying them. It compares the capacity-matched five-branch options:

- `option_02_wide_spline`: five `4 -> 8` B-spline branches, 57,388 parameters.
- `option_05_wide_sine`: five `4 -> 8` SineKAN branches, 57,828 parameters.

Both runs use a periodic 10 x 10 nearest-neighbour antiferromagnetic Heisenberg
model, H=128, seed 101, 100 samples per update, 500 Adam updates, constant
learning rate 5e-4, the native learned complex phase head, and no Marshall,
U(1), C4v, or spin-parity constraint. Local energy is evaluated over all 100
samples and all 200 bonds together. There is no retry, resume, fallback, or
independent final evaluation.

Each arm writes a flushed `training.csv`, `protocol.json`, `result.json`, log,
and checkpoint. The analyzer validates all 500 rows and creates individual and
combined energy and timing figures under the result root's `analysis-output/`.
