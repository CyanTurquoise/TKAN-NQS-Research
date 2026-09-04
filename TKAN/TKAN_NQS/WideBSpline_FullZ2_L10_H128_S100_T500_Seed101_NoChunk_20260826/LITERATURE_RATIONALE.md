# Literature and transfer boundary

The parent branches are the installed `keras_efficient_kan.KANLinear`
implementation: last-axis LayerNorm followed by a ReLU base path and a separate
Cox--de Boor B-spline path. The five wide branches share dimensions `4 -> 8`
and use spline orders 0 through 4. This is not the EKAN gated
`x * [B(x), SiLU(x)]` construction.

This derivative applies the finite-group Reynolds operator to the exact
KANLinear-shaped branch. LayerNorm affine terms and fixed grid rows are tied in
adjacent input pairs, the ReLU base kernel and bias are projected, and each
basis-slot `4 -> 8` spline block is projected separately. Every surrounding
TKAN and head map is constrained in the same representation.

The physical non-identity action is the fixed-site global spin flip
`s_i -> 1-s_i`. It is not spatial reversal, C4v, U(1) fixed magnetization,
legacy spin-parity orbit averaging, or gauge Z2. The resulting wavefunction
targets the even character `psi(1-s)=psi(s)` only.

Finite-group equivariance justifies the mathematical constraint, but no scoped
source establishes that this particular KANLinear-TKAN adaptation improves an
autoregressive neural quantum state. The raw tensor shapes and 57,388 stored
trainable scalars are preserved, while Reynolds projection leaves 28,694
effective degrees of freedom. Any performance comparison therefore includes
the effect of reduced capacity and is not a capacity-matched attribution.
