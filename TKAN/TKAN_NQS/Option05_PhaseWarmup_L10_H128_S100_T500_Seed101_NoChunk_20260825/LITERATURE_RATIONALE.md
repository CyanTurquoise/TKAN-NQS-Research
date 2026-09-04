# Literature rationale: phase-first optimization schedule

The DOI-verified primary reference is Szabo and Castelnovo, *Neural network wave
functions and the sign problem*,
[doi:10.1103/PhysRevResearch.2.033075](https://doi.org/10.1103/PhysRevResearch.2.033075).
They report that learning nontrivial sign structure can obstruct neural VMC. Their
protocol first optimized a separate phase network while setting the log-amplitude
identically to zero, then jointly optimized amplitude and phase. In their actual
L10 square-lattice experiments, this used a global 24-replica convolutional
phasor ansatz, stochastic reconfiguration, 5,000 samples, 20,000 phase-only calls,
and 60,000 joint calls with changing learning rates.

This arm transfers only the ordering idea. The fixed-vertical Option-5 model is
byte-identical to its successful parent. A single Adam optimizer is built on all
variables before training. Calls 1-125 update only the existing Dense(2) phase
head; calls 126-500 update the complete model without resetting weights,
optimizer slots, or iteration count.

This is not a faithful reproduction. Because TKAN shares its recurrent trunk
between probability and phase, freezing the probability function also requires
freezing that trunk. The warm-up therefore trains only 258 phase-head parameters,
and the frozen initial autoregressive probability is nonuniform rather than the
paper's uniform amplitude. The 125/375 split preserves the paper's one-quarter
phase-only fraction inside the user's fixed 500-call budget. Its effect under
constant-learning-rate Adam is a new isolated transfer hypothesis.
