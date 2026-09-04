# Option-5 fixed-vertical 11-phasor phase-head ablation

This copy-on-write arm keeps the best bare TKAN recurrence and probability model
unchanged. It retains `Dense(2) -> pi * softsign` as a phase anchor and adds ten
learned symmetric residual phasors per spin channel. The zero offset kernel and
conjugate-pair biases preserve the parent wavefunction at initialization.

The full model has 60,408 parameters, only 64 more than bare Moss. The matched
run uses periodic L10, H128, 100 samples/update, 500 Adam updates, constant 5e-4,
seed 101, the full 100-by-200 connected batch, no chunking, and no Marshall or
other symmetry constraint. The literature file separates the published global
phasor architecture from this local causal TKAN transfer.
