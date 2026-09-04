# Provenance and implementation boundary

This directory is an isolated derivative. No source outside this directory is
modified. `source_manifest.json` records every old file consumed by the work and
the paper authors' executable commit.

The target paper is arXiv:2410.00435v4. Its proposed EKAN workflow is:

1. lift raw features into the gated representation;
2. evaluate cubic B-splines and SiLU on scalar or invariant gate coordinates;
3. multiply each basis value by its represented input component;
4. project raw weights and biases into the equivariant subspaces;
5. apply the EKAN linear map;
6. update grids from sample quantiles while refitting weights to preserve outputs;
7. remove output gate scalars after the final layer.

The authors' repository adds a learned `0.1`-scaled bilinear residual after the
lift and after each EKAN layer, although that residual is not specified in the
paper. For the literal `Z(2)` regular/permutation representations used here, the
authors' own `bilinear_weights` routine produces zero active parameters, so the
official executable residual is identically zero. The TensorFlow Z(2) port is
therefore simultaneously faithful to the paper equations and the active author
code path for this representation. This statement does not extend to arbitrary
non-permutation representations.

The local Moss project implements a different operation: it appends globally
bit-flipped configurations to a C4v orbit and averages probabilities. It is used
only to identify the intended physical global-spin-flip transformation; none of
its code is copied into this implementation.

The pinned author's coordinate-wise grid update also breaks literal Z(2)
equivariance once paired coordinate grids diverge. The isolated port keeps that
method for cross-framework reproduction and supplies an orbit-closed, pair-tied
correction. A full-size recurrent-NQS diagnostic then found that repeating the
corrected pseudoinverse refit at training steps 1 and 6 produced non-finite model
values immediately after the second refit. That failed run is preserved under
`results/failed_adaptive_grid_ekan_z2_option05_l10_h128_s100_t200_seed101_20260824/`.
The performance protocol therefore uses the paper-supported fixed-grid mode for
all arms. It does not retry, regularize, or silently replace the failed refit.

Two model contracts are kept separate:

- `DropInZ2EKANTKANNQS` replaces each option-5 branch while preserving the old
  TKAN interface. Each branch is Z(2)-equivariant, but the complete cell is not.
- `FullyZ2EquivariantEKANTKANNQS` also constrains every surrounding recurrent
  projection, coefficient, bias, aggregation map, and readout. This is the model
  allowed to claim exact global spin-flip invariance.

Both use the literal two-dimensional regular representation with swap generator
`[[0, 1], [1, 0]]`. It matches the NQS's two-component one-hot spin encoding and
keeps the option-5 branch interface `[batch, 4] -> [batch, 8]`.
