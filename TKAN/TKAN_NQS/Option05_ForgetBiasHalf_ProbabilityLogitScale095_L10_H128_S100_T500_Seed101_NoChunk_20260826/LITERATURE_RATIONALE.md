# Literature rationale: fixed probability-logit scale 0.95

Jreissaty et al. show that broad output-weight distributions combined with the
final softmax can localize autoregressive neural quantum states, suppress
entanglement, and affect VMC convergence
([arXiv:2509.12365](https://arxiv.org/abs/2509.12365)). Hibat-Allah et al.
establish the normalized autoregressive probability construction from per-site
softmax conditionals
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).

No scoped primary NQS paper was found that trains a fixed probability-logit
temperature, prescribes 0.95, or targets Heisenberg connected-state amplitude
ratios this way. This is therefore a transfer hypothesis, not a published
prescription.

The exact old-best diagnostic methodology was reproduced byte-for-byte before
calibration. On the frozen half-bias checkpoint, scale 0.95 raises the opposite-
bond flip-ratio magnitude from `0.7770420313` to `0.7928724885`, compared with
Moss `0.7882153392`, and moves off-diagonal energy/site from `-0.5010632873` to
`-0.5065370202`, compared with Moss `-0.5067993164`. Phase remains better than
Moss. Frozen total energy does not improve because the self-sampled opposite-
bond fraction falls and the diagonal term worsens. A fresh training benefit is
therefore unverified.

Scaling by 0.95 retains exact softmax normalization and corresponds to
temperature `1/0.95 = 1.0526315789`. It adds no parameter and changes no phase,
recurrent, Hamiltonian, optimizer, sampling-budget, or chunking behavior.
