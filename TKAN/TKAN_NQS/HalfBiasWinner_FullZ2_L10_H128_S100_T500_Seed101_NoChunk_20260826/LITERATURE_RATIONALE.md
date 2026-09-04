# Literature and transfer boundary

This experiment combines two mechanisms whose evidence must remain separate.

The retained parent uses a +0.5 initial forget bias. General recurrent-network
literature supports positive forget biases and shows that their scale affects
memory and saturation, but the completed parent rationale found no scoped
recurrent-NQS/VMC study selecting +0.5. That value remains a local TKAN-NQS
optimization hypothesis, not a published NQS prescription.

The symmetry intervention uses the finite-group Reynolds operator. For the
non-identity global spin flip, adjacent feature coordinates carry copies of the
two-dimensional regular representation. Each affine map is replaced in the
forward pass by the average of its identity- and swap-transformed versions.
The same operation is applied to every SineKAN amplitude block and trainable
frequency pair. This construction follows the mathematical finite-group
equivariance principle used by EKAN, while its application to this particular
SineKAN TKAN cell and its spatial frontier paths is a new local adaptation.

The physical action is `s_i -> 1 - s_i` at every fixed site. It is not spatial
reflection, reversal of the snake sequence, C4v averaging, fixed-magnetization
U(1), or gauge Z2. The model targets only the even character
`psi(1-s) = psi(s)`. It does not implement the odd character.

The legacy spin-parity orbit wrapper is deliberately disabled. This does not
mean that the Z2-on model lacks global-spin-flip symmetry: it means the same
physical transformation is enforced internally by constrained conditional
maps rather than by an additional whole-configuration orbit average.

No scoped source establishes that internal global-spin-flip constraints improve
the energy, convergence, or runtime of this retained winner. The full-Z2 model
has 60,475 stored trainable scalars but only 30,241 analytically effective
degrees of freedom. Any comparison with the unconstrained 60,475-effective
parent therefore measures the complete constraint intervention, including its
capacity reduction, and is not a capacity-matched causal attribution.
