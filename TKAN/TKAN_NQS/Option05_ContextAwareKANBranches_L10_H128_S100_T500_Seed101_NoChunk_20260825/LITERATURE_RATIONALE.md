# Literature rationale: context-aware SineKAN branches

Four primary references were verified through scholarly APIs: TKAN
([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)), KAN
([arXiv:2404.19756](https://arxiv.org/abs/2404.19756)), Hibat-Allah et al.
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)),
and Moss et al. ([arXiv:2502.17144](https://arxiv.org/abs/2502.17144)).

The original TKAN architecture intentionally forms each RKAN branch input from
the current input and that branch's previous substate (Eq. 8), concatenates the
branch outputs (Eq. 13), and uses them to determine the output gate (Eq. 14).
The live Option-5 code follows this design. Therefore the narrow KAN pathway is
paper-faithful, not a bug.

For the square-lattice NQS, however, the previous spin has width two and each
branch state width eight. The five nonlinear branches never directly see the
H128 mixed lattice hidden vector; roughly 85% of the parameters remain in the
ordinary main recurrent kernel. The 2D RNN-NQS literature shows why explicit
causal lattice context is useful, and the fixed vertical-hidden arm is the only
tested TKAN change that improved the parent endpoint.

This ablation therefore adds one `H -> A` projection to each existing branch,
where H=128 and A=4. The branch input becomes its original spin and substate
terms plus the projected mixed chain-plus-upper hidden used by the successful
parent recurrence. The new `[5,128,4]` tensor is zero initialized, so the initial
wavefunction and all original weights remain the parent exactly. It adds 2,560
parameters, producing 60,388 total, 44 above bare Moss.

This is a new capacity-matched NQS transfer hypothesis. No cited paper tests this
equation, and it does not change the fact that KAN aggregation controls only the
output gate.
