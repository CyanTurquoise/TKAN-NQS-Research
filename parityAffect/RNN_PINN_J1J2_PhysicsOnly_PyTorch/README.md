# Coupling-conditioned RNN-PINN, PyTorch L=8 implementation

This folder is an isolated PyTorch reorganization of
`RNN_PINN_J1J2_PhysicsOnly`. It exists because the TensorFlow implementation
could not complete one `L=8`, `S=100` optimizer step within the available
40 GiB host-memory and 48 GiB GPU limits.

The scientific contract is unchanged:

- periodic square lattice with `L x L` binary spins;
- the parityAffect four-neighbour autoregressive MD-RNN amplitude and phase
  heads, with exact log-softmax probabilities and a linear phase output;
- row-wise conditioning on `g = J2/J1` at every recurrent site;
- `H(g) = H1 + g H2`, with `J1 = 1`;
- condition-centred VMC energy covariance estimator;
- stationary-Schrodinger variance residual;
- coupling-gradient residual with mixed parameter/coupling derivatives;
- no DMRG, Marshall sign, U(1), or point-group constraints.

`tf_initialization_seed991.npz` is an exact export of the TensorFlow
seed-991 weights. `validate_tf_reference.py` checks fixed-state probabilities,
complex log amplitudes, local energies, and `dH/dg` rows across frameworks.
`validate_tf_fixed_gradient.py` additionally checks the full fixed-batch loss,
all condition-resolved physics terms, and all 18 parameter-gradient tensors
against the TensorFlow implementation.

The intended comparison is one finite-budget seed:

- baseline: unchanged parent `parityAffect`, `L=8`, 1000 steps, 100 samples,
  seed 991, final evaluation with 10,000 samples;
- PINN: this folder, the same lattice/training budget/seed, 50 samples each at
  `g=0` and `g=0.5`, and 10,000 final samples per coupling.

Only the PINN `g=0` row uses the same Hamiltonian as the parityAffect baseline.
This is an end-to-end feasibility comparison, not an isolated loss ablation:
the PINN also has coupling-adapter parameters and splits its update samples
between two Hamiltonians. The parent parityAffect control retains its clipped
softmax probabilities and bounded `pi * softsign(phase_head)` output, so phase
parameterization is another declared difference.

Run tests with:

```sh
/path/to/envLists/TorchPINN/bin/python -m pytest -q -p no:cacheprovider \
  /path/to/UHFRNN/parityAffect/RNN_PINN_J1J2_PhysicsOnly_PyTorch/tests
```
