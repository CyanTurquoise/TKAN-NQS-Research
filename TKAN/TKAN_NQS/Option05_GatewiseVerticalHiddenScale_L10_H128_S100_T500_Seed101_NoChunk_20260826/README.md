# Gatewise vertical-hidden scale arm

This copy-on-write arm starts from the completed Option-5 periodic winner with
0.12 probability-head initialization and +0.5 forget-bias initialization. It
adds one zero-initialized trainable vector of three scalars. Each scalar changes
only the ordinary upper-hidden contribution to one packed main block: input,
forget, or candidate.

The locked experiment remains `L=10`, `H=128`, 100 samples per step, 500 steps,
Adam learning rate `5e-4`, seed 101, periodic square Heisenberg, complex bare
wavefunction, no Marshall rule or symmetry projection, and one full unsliced
20,000-connected-configuration local-energy evaluation per step. The model has
60,478 trainable parameters.

The runner requires exactly one visible GPU and intentionally has no CPU
fallback. It records the protocol, per-step energy/timing CSV, result summary,
learned deltas, and checkpoint. The standard post-run analysis must generate
the energy-per-site-versus-step figure named in the protocol.

No 500-step run is launched by this implementation task.
