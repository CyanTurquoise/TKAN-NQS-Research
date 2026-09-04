# Position-conditioned option 5

This isolated experiment adds the normalized absolute position of the current
snake-scan site to the former option-5 TKAN cell input.

The cell input is `[previous_spin_one_hot(2), current_x, current_y]`, with
`x,y` linearly normalized to `[-1,1]`. The locked protocol is L10, H128,
100 samples per update, 200 updates, Adam at `5e-4`, seed 101, full-batch local
energy, and no final evaluation.

All former source files and result artifacts are read-only dependencies whose
SHA-256 values are checked before training.
