# One-dimensional snake TKAN-NQS implementation and test summary

> **Publication audit note (2026-09-05):** the external OriginalModel source
> referenced by the historical manifest later received the batch-major branch
> transpose correction. Do not reuse the older byte-identical-upstream wording
> for the current live TKAN file.

## Outcome

The original multidimensional RNN state producer has been replaced by an
unchanged one-branch TKAN cell behind the same neural-quantum-state boundary:

```text
sample(num_samples) -> binary configurations [B,L^2]
log_probsamps(configurations) -> log P [B], complex log Psi [B]
```

The Hamiltonian, local-energy ratio, detached covariance-gradient VMC update,
and streaming evaluation modules retain the `parityAffect` methodology.
`train.py` and `evaluate.py` are byte-identical copies.

All implementation and artifacts are confined to this new directory. A broad
SHA-256 manifest currently verifies 69 pre-existing source files, including the
provenance-locked original TKAN source, as unchanged.

## Model boundary

The implemented `SnakeTKANNQS` uses:

- y-major serpentine traversal with returned flat storage `x*L+y`;
- zero two-vector BOS at the first site;
- the previous sampled or supplied spin as the next two-state one-hot input;
- original TensorFlow `TKANCell` state `[h,c,q1]` with dimensions
  `[B,128]`, `[B,128]`, and `[B,2]`;
- exactly one RKAN/KAN branch;
- separate two-state probability and phase heads;
- `log Psi = 0.5 log P + i theta`;
- 51,250 trainable parameters at H=128.

There is no parity feature, residual physics adapter, Marshall rule, U(1) mask,
C4v projection, coupling-conditioned input, or other external physical bias.

One TKAN branch is a deliberate fidelity boundary. The unchanged upstream
TensorFlow code directly reshapes stacked branch output with a layout that mixes
batch examples when more than one branch is used. Keeping one branch preserves
the original source and passes exact batch-independence tests.

## Validation evidence

- 19 focused CPU tests pass.
- Exact enumeration on L=2 gives normalized autoregressive probability.
- Sample frequencies agree with scored probabilities.
- Future-suffix changes leave the next conditional distribution unchanged.
- Full-batch permutation leaves every configuration score unchanged.
- Every TKAN, KAN, probability-head, and phase-head variable has a finite,
  nonzero gradient.
- The full-plaquette L10 J1-J2 connector has 200 unique J1 and 200 unique J2
  bonds, with both diagonal orientations and no J1/J2 overlap.
- The new Heisenberg evaluator matches the old evaluator exactly.
- Both Heisenberg and J1-J2 execute finite compiled VMC updates.
- Cross-lattice checkpoint restoration includes the KAN base, spline,
  layer-normalization, grid, TKAN, and head state.
- A real RTX 4090 D smoke test places the forward tensor on GPU, checks finite
  gradients, and changes TKAN, probability-head, and phase-head weights.

Persistent GPU evidence is in `results/gpu_smoke.log`.

## L10 GPU training tests

Both tests used seed 101, H=128, 100 samples per VMC update, energy chunks of
two samples, bond chunks of 32, learning rate 5e-5, and ten updates. Heisenberg
ran on host GPU 0 and J1-J2 on host GPU 1.

| System | First mean E/site | Final mean E/site | Best mean E/site | Final-first | First trace | Later mean step |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Heisenberg | 0.49477207 | 0.49201279 | 0.49201279 | -0.00275928 | 137.13 s | 16.63 s |
| J1-J2, J2/J1=0.5 | 0.74098679 | 0.73656555 | 0.73656555 | -0.00442123 | 288.17 s | 32.43 s |

These are 100-sample stochastic training means, not final variational-energy
estimates. The values remain far above the physical ground-state references.
Ten fresh-start updates establish functional GPU integration only; they do not
establish convergence or model quality.

## Evaluation status

The two requested 10,000-sample final evaluations were started after training
and then stopped and discarded on explicit user instruction. No final evaluation
energy, error bar, `evaluation.csv`, or `result.json` is reported. Because the
unchanged runner writes its checkpoint only after evaluation, these interrupted
runs also have no checkpoint. This boundary is recorded in
`results/requested_l10_seed101_20260818/EVALUATION_DISCARDED.md`.

## Reference lines used in the figure

The energy figure compares the short training curves against reference lines,
but does not treat unmatched references as controls.

### Heisenberg L10 PBC

- closest former H128 zero-feature control: -0.67067924, 10,000-sample
  evaluation; it still contains a learned zero-feature residual adapter;
- former H128 Neel arm: -0.67072599, 10,000-sample evaluation;
- refined SSE-QMC: -0.67155267(5), reported in
  [Chen and Heyl et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC11392813/).

### Full-square J1-J2, J2/J1=0.5, L10 torus

- best former local single-seed record: -0.47108 with Monte Carlo standard
  error about 0.00247; it is an unmatched H32/feature-conditioned result;
- variance-extrapolated VMC: -0.49781(2),
  [Hu et al.](https://arxiv.org/abs/1304.2630);
- truncation-error-extrapolated DMRG: -0.4988, with no reliable L10 error bar,
  [Gong et al.](https://arxiv.org/abs/1311.5962).

## Artifacts

- `model.py`: clean snake-TKAN NQS interface.
- `physics.py`: Heisenberg and fixed full-plaquette J1-J2 local energies.
- `train.py`, `evaluate.py`: unchanged methodology copies.
- `tests/test_snake_tkan_nqs.py`: contract and workflow tests.
- `results/requested_l10_seed101_20260818/`: complete training CSVs/logs and
  explicit evaluation-discard records.
- `figures/energy_vs_steps.svg`: editable primary quantitative figure.
- `figures/energy_vs_steps.pdf`, `.tiff`, `.png`: companion exports.
- `introduction_figures/SnakeTKANNQS.png`: code-grounded architecture figure.

The result should be interpreted as a validated implementation and short GPU
integration test, not as evidence that a ten-step unbiased TKAN ansatz has found
either ground state.
