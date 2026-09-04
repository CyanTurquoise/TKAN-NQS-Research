# Literature rationale: local conditional phasor phase head

## Search and verified primary references

The sign-learning search and DOI verification confirmed:

1. Szabo and Castelnovo, *Neural network wave functions and the sign problem*,
   [doi:10.1103/PhysRevResearch.2.033075](https://doi.org/10.1103/PhysRevResearch.2.033075).
   They separate amplitude and phase networks and show that a phase given by the
   argument of a sum of complex phasors can learn the square-lattice
   antiferromagnetic sign structure more reliably than ordinary phase CNNs.
2. Hibat-Allah et al., *Recurrent neural network wave functions*,
   [doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358).
   Their normalized autoregressive RNN wave function uses a separate conditional
   phase output that is absent from ancestral sampling.
3. Sharir et al., *Deep Autoregressive Models for the Efficient Variational
   Simulation of Many-Body Quantum Systems*,
   [doi:10.1103/PhysRevLett.124.020503](https://doi.org/10.1103/PhysRevLett.124.020503).
   Autoregressive normalization is determined by the probability conditionals;
   a separate phase representation does not change that normalization.

## Transfer and boundary

The live audit disproved a simpler phase-scale explanation: both Moss and Option
5 already use `pi * softsign(Dense(2))`. The genuine open question is whether
that ordinary local phase head has an optimization bias that the phasor
representation avoids.

This arm starts from the best bare TKAN spatial model, fixed vertical hidden, and
retains its original phase as one phasor anchor. For each current spin value it
learns ten additional affine phase offsets and returns the argument of the
eleven-phasor sum. The offset kernel is exactly zero initially and its biases are
five conjugate angle pairs, so their resultant is positive real and the complete
initial wavefunction matches the fixed-vertical parent up to float32 tolerance.
The probability head, recurrence, sampling distribution at fixed shared weights,
Hamiltonian, and VMC logic are unchanged.

This is not a reproduction of Szabo-Castelnovo. Their phase model used 24 global
convolutional replicas, stochastic reconfiguration, a separate amplitude
network, far more updates, and 5,000 samples. Eleven is selected only because the
local `Dense(20)` offset head makes the complete H128 model 60,408 parameters, 64
above bare Moss's 60,344 and closer than ten total phasors. The performance claim
is therefore an isolated TKAN transfer hypothesis, not a paper result.
