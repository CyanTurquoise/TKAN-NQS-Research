# Literature and transfer boundary

The parent is the unchanged local implementation of the shallow wide SineKAN
option: five `4 -> 8` branches, eight sinusoidal slots per input coordinate,
trainable frequencies, fixed phases, a corrected TKAN recurrence, and dense
probability and phase heads. Sinusoidal edge functions provide a periodic
functional bias; they do not by themselves enforce a physical lattice or spin
symmetry.

This derivative adds a finite-group Reynolds constraint. Adjacent coordinates
carry copies of the two-dimensional regular representation of Z2. SineKAN
frequency and fixed-phase rows are tied within input pairs, flattened amplitude
maps are projected with the corresponding block action, and every surrounding
affine map is projected in the forward pass. This is a direct mathematical
adaptation of finite-group equivariance, not a reproduction of a published
SineKAN-TKAN neural quantum state.

The non-identity physical action is the fixed-site global spin flip
`s_i -> 1-s_i`. It is not spatial reversal, C4v, U(1) fixed magnetization,
legacy spin-parity orbit averaging, or gauge Z2. The model targets the even
character `psi(1-s)=psi(s)` only.

No scoped result establishes that this constraint improves the wide SineKAN
baseline. Although the raw trainable tensor shapes and 57,828 stored scalars
are retained, Reynolds projection leaves 28,914 effective degrees of freedom.
Performance therefore measures the full symmetry intervention, including its
capacity reduction, rather than a capacity-matched basis comparison.
