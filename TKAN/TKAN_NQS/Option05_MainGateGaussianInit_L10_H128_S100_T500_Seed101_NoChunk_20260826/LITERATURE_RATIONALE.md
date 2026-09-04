# Literature rationale: Gaussian initialization of the packed main gates

Jreissaty et al., *Entanglement and optimization within autoregressive neural
quantum states*, Physical Review Research 8, 013147 (2026),
[doi:10.1103/t2cg-kr7y](https://doi.org/10.1103/t2cg-kr7y), study complex
autoregressive RNN wavefunctions under variational Monte Carlo. Their tested
Gaussian initialization draws network weights and biases independently from a
zero-mean distribution with a shared width. For their one-dimensional
Heisenberg benchmark, a tuned Gaussian width reduces average convergence time
relative to Xavier-Glorot initialization. Their Figure 6 places the best width
near 0.08--0.10 around hidden width 100 and shows that the preferred width moves
downward as model width grows.

The live 10x10 TKAN winner already tested probability-head scales, Gaussian
initialization of the two small directional spin kernels, square-modulus output,
late learning-rate changes, phase schedules, KAN candidate/cell routing, and
several explicit spatial paths. It has not tested Gaussian initialization of the
ordinary packed main gate transform. At H=128, the current input kernel starts
with standard deviation about 0.072 and the packed recurrent kernel about 0.051.

This arm changes only those two existing tensors: `cell.kernel:[2,384]` and
`cell.recurrent_kernel:[128,384]`. Both receive deterministic stateless draws
from `N(0,0.08^2)` using distinct seeds. The input/forget/candidate bias remains
`[0,1,0]`; the successful 0.12x probability-head initialization, phase head,
SineKAN branches, and every zero-delta spatial/KAN adapter remain bitwise the
parent initialization. The parameter count and every forward equation are
unchanged.

This is a narrowly controlled transfer hypothesis, not a reproduction of the
paper. The paper uses a vanilla RNN, a one-dimensional ten-site Heisenberg
system, 500 samples per update, and a larger learning rate. It initializes the
complete parameter set with a common Gaussian width, whereas this experiment
preserves the already validated TKAN-specific initialization and changes only
the analogous packed main-gate map.
