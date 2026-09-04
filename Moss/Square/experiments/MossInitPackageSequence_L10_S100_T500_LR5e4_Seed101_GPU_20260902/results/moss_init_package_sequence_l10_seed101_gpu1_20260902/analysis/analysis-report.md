# Moss initialization-package sequence: seed-101 result

## Answer

The cumulative sequence alternates between the quantum and classical basins:
S0 succeeds, replacing the head kernels in S1 collapses, replacing `Wmerge` in
S2 restores the quantum solution, and replacing the candidate kernel/bias in S3
collapses again. Therefore the former failure is not explained by one universally
good Moss tensor. It depends on compatibility among candidate, carry projection,
readout heads, and the fixed update/reset initialization.

| Stage | Last-10 train E/N | Fresh E/N ± MC SE | Off-diagonal E/N | Exact Neel | Unique fraction |
|---|---:|---:|---:|---:|---:|
| S0 Moss package | -0.65339728 | -0.65271360 ± 0.00040880 | -0.50441868 | 0.000 | 1.000 |
| S1 independent heads | -0.49017490 | -0.49006030 ± 0.00041702 | -0.00275527 | 0.571 | 0.062 |
| S2 + independent Wmerge | -0.65271907 | -0.65369678 ± 0.00039516 | -0.50299671 | 0.000 | 1.000 |
| S3 + independent candidate | -0.49139904 | -0.49154493 ± 0.00040287 | -0.00453994 | 0.569 | 0.090 |

## Adjacent changes

- S0→S1, head kernels: +0.16265330 E/N; the model loses
  about 0.502
  E/N of off-diagonal contribution and reaches 57.1% exact Neel samples.
- S1→S2, `Wmerge`: -0.16363648 E/N; quantum support and
  approximately -0.503 E/N off-diagonal energy return.
- S2→S3, candidate kernel/bias: +0.16215184 E/N; the
  model returns to 56.9% exact Neel samples.

## Mechanistic interpretation

The head replacement is the first collapse trigger in this order, but it is not
intrinsically bad because changing `Wmerge` immediately rescues the same heads.
Likewise, the former candidate tensors are harmful only after the former heads
and carry projection are already present. This supports a coordinate-matching or
initialization-compatibility mechanism rather than a single-component mechanism.

S3 reproduces the former model's failure class without replacing factorial-D's
update/reset tensors. Thus candidate/carry/head initialization is sufficient to
recreate collapse under this fixed update/reset draw, although S3 is not the
literal former direct-GRU initialization.

## Evidence boundary

This is a controlled cumulative one-seed result. Adjacent differences are
conditional on the preceding stages and cannot be interpreted as independent
main effects. The 2,000 samples estimate Monte Carlo uncertainty for each fixed
checkpoint, not initialization or training-seed uncertainty.
