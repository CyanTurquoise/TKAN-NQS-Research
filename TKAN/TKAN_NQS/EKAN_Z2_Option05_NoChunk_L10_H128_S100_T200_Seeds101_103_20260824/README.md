# TensorFlow Z2-EKAN replacement for option 5

This isolated directory ports the EKAN workflow from Hu, Wang, and Lin,
*Incorporating Arbitrary Matrix Group Equivariance into KANs*
(arXiv:2410.00435v4), replaces the five option-5 TKAN sublayers, and compares
the replacements with fresh option-5 controls. No file outside this directory
was modified. Neither scoring nor local-energy evaluation uses partitioning.

## Implementations

- `ekan_tf.py` implements the paper workflow in TensorFlow: Cox-de Boor bases,
  gated basis activations, projected equivariant weights and biases, lift, final
  gate removal, and output-preserving grid refitting.
- `z2_ekan.py` specializes the literal regular representation of `Z(2)` to the
  option-5 branch interface `[batch, 4] -> [batch, 8]`. Its swap-pair projectors
  are analytic and require no SciPy dependency at runtime.
- `DropInZ2EKANTKANNQS` changes only the five branch modules. The branches are
  equivariant, but the complete recurrent NQS is not.
- `FullyZ2EquivariantEKANTKANNQS` also constrains every input/state projection,
  recurrent gate, branch coefficient, aggregation map, bias, probability head,
  and phase head. This model is globally spin-flip invariant up to float32
  accumulation error.

The actual-author PyTorch fixture is pinned to commit
`5608595e771131375499787d5d35533a1778e69a`. TensorFlow matches the author code
for projected weights, biases, spline bases, gated activations, forward outputs,
input and parameter gradients, one synchronized SGD update, and the author's
grid update. The authors' undocumented bilinear residual has zero active
parameters for the chosen regular representation.

## Workflow findings

The author's coordinate-wise grid update breaks Z2 equivariance when the two
coordinates of a swapped pair acquire different grids. The port retains this
path for exact reproduction and adds an orbit-closed, pair-tied correction.

A full-size diagnostic showed a second problem specific to this recurrent NQS:
repeated projected pseudoinverse refits at steps 1 and 6 made the drop-in model
non-finite immediately after the second refit. The failed run is preserved and
documented in `FAILED_ADAPTIVE_GRID_DIAGNOSTIC.md`. The performance comparison
therefore uses fixed uniform grids for all arms. It does not use a retry,
regularizer, or numerical fallback.

## Locked performance protocol

- periodic square Heisenberg model, `L=10`, `J1=1`, `J2=0`;
- `H=128`, five branches, branch dimensions `4 -> 8`;
- 100 samples per update, 200 updates, Adam `5e-4`;
- seeds 101, 102, and 103, executed serially on the same RTX 4090 D;
- one local-energy call over all 100 samples and all 200 bonds, reshaped to
  20,000 connected configurations;
- no Marshall sign, U(1), C4v, final evaluation, or adaptive grid update.

Raw/effective parameter counts are:

| Arm | Raw | Effective |
|---|---:|---:|
| Option 5 | 57,828 | 57,828 |
| Drop-in Z2 EKAN | 57,608 | 56,978 |
| Full Z2 EKAN | 57,608 | 28,804 |

## Result

The predeclared primary metric is the mean energy per site over steps 191-200;
lower is better.

| Arm | Trailing-10 energy/site, mean +/- SD | Final energy/site, mean +/- SD | Training time, mean +/- SD |
|---|---:|---:|---:|
| Option 5 | -0.51739585 +/- 0.03863447 | -0.52107947 +/- 0.04620150 | 38.868 +/- 0.191 s |
| Drop-in Z2 EKAN | -0.12148216 +/- 0.01988224 | -0.12795513 +/- 0.02455614 | 124.205 +/- 0.176 s |
| Full Z2 EKAN | -0.25892452 +/- 0.15296642 | -0.27449393 +/- 0.16286187 | 142.218 +/- 0.872 s |

Against option 5, the paired trailing-10 differences were `+0.39591369/site`
for the drop-in arm and `+0.25847133/site` for the full Z2 arm. Both replacements
were higher-energy in all three paired seeds. With only three pairs, the exact
two-sided sign-flip p-value is `0.25` for each contrast (`0.50` after Holm
adjustment), so these are strong finite-budget observations rather than a broad
population claim.

Within this 200-step protocol, the direct EKAN replacement is inappropriate:
it is slower and optimizes to substantially higher energy than option 5. The
full Z2 constraints improve the observed mean relative to the drop-in EKAN, but
they do not close the baseline gap and reduce effective capacity to 28,804, so
the effect cannot be attributed to the EKAN sublayer alone.

## Verification and artifacts

Run the isolated suite:

```sh
../../Env/TKANQS/bin/python -B -m pytest -p no:cacheprovider tests -q
```

Current result: `26 passed`. `verify_sources.py` also confirms seven immutable
external/local inputs and eleven isolated runtime artifacts. All nine trained
checkpoints restore and score finitely. The trained full model's maximum observed
global-flip errors are `2.2888184e-5` for total log probability and
`1.1444092e-5` for complex `log_psi`, below the declared float32 tolerance
`3e-5`; see `analysis-output/trained-model-verification.json`.

Primary artifacts:

- `analysis-output/analysis-report.md`;
- `analysis-output/stats-appendix.md`;
- `analysis-output/numeric-summary.json`;
- `analysis-output/combined-training.csv`;
- `analysis-output/figures/figure-01-energy-per-site-vs-step.{pdf,svg,png}`;
- `analysis-output/figures/figure-02-endpoint-and-runtime.{pdf,svg,png}`;
- `results/ekan_z2_staticgrid_option05_l10_h128_s100_t200_seeds101_103_20260824/`.
