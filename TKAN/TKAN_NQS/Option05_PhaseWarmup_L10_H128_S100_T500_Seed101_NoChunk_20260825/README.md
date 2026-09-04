# Option-5 fixed-vertical phase-first schedule

This arm changes no model code or parameters. It starts from the best bare TKAN
model and uses one Adam optimizer at constant 5e-4: the original phase head alone
is updated for calls 1-125, followed by all variables for calls 126-500. Optimizer
state and iteration count are continuous across the transition.

All other conditions remain periodic L10, H128, 100 samples/update, seed 101,
full 100-by-200 local energy, no chunking, learned complex phase, and no Marshall
or other symmetry constraint. The literature file states why this is a limited
TKAN transfer rather than a reproduction of the published two-stage protocol.
