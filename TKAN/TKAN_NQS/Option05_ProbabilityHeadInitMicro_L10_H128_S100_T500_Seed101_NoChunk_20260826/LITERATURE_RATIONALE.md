# Literature rationale: probability-head initialization micro-sweep

Jreissaty et al. ([arXiv:2509.12365](https://arxiv.org/abs/2509.12365))
connect autoregressive-RNN output scale, initial entanglement, and VMC
convergence. Szabo and Castelnovo
([arXiv:2002.04613](https://arxiv.org/abs/2002.04613)) also separate the
optimization of amplitude and sign, beginning sign learning from uniform
amplitudes.

The locked 0.12-times probability-head initialization was the best completed
TKAN arm, while 0.10 and 0.14 were worse. These siblings refine that already
isolated factor at 0.11 and 0.115. They change only the initialized Dense(2)
probability kernel; every recurrent/phase parameter, equation, sampler,
Hamiltonian, optimizer, and VMC setting remains identical. The exact scales are
exploratory TKAN values, not values prescribed by either paper.
