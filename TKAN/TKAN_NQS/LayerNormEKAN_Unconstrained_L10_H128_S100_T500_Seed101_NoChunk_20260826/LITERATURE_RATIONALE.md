# Rationale and evidence boundary

Hu, Wang, and Lin's EKAN construction enforces finite-group equivariance by
Reynolds-projecting learned affine maps while retaining gated KAN basis
functions (*Incorporating Arbitrary Matrix Group Equivariance into KANs*,
[arXiv:2410.00435](https://arxiv.org/abs/2410.00435)). The constrained parent
specializes that mechanism to the adjacent-pair regular representation of
global spin flip. This arm removes those projectors and the matching pair tie
on LayerNorm affine vectors, while leaving the basis and raw capacity intact.

Autoregressive neural quantum states obtain exact normalization from normalized
conditionals and ancestral factorization, independently of an internal Z2
constraint (Hibat-Allah et al., *Recurrent Neural Network Wave Functions*,
[Phys. Rev. Research 2, 023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).
Accordingly, removing Z2 projection should enlarge the learned hypothesis
class without changing normalization or causality.

This is a mechanistic control, not a literature-backed prediction that the
unconstrained arm will train better. It simultaneously releases all
Z2-constrained maps because a partially released path would no longer be the
exact Z2-off counterpart of the full constrained model. Raw parameter count is
matched; effective degrees of freedom are deliberately not matched. One seed,
500 correlated optimizer steps, and no independent evaluation cannot establish
general superiority or isolate which projected submap matters.
