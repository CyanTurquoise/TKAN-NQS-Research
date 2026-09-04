# Unconstrained LayerNorm EKAN control

This copy-on-write arm is the missing Z2-off control for the live five-branch
LayerNorm EKAN family. It preserves the constrained arm's five `4 -> 8`
branches, `H=128`, EKAN lift, gated cubic B-spline plus SiLU basis (`grid=3`,
`order=3`, seven bases), fixed uniform grids, LayerNorm location and epsilon,
TKAN recurrence, heads, snake traversal, and every raw trainable tensor shape
and seeded initial value. It changes only how those tensors are used:

- lift, EKAN, recurrent, aggregation, and head tensors are used directly,
  without Reynolds averaging;
- each LayerNorm has ordinary independent four-entry `gamma` and `beta`
  vectors instead of projecting them into adjacent-pair ties.

The model therefore has 57,648 raw and 57,648 effective trainable parameters.
The constrained parent stores the same 57,648 raw values but exposes 28,824
independent effective degrees of freedom. This control is intentionally not
globally spin-flip invariant. It performs no Marshall phase, U(1), C4v,
spatial/legacy parity, or orbit averaging.

The locked run is a periodic `10 x 10` nearest-neighbour antiferromagnetic
Heisenberg VMC test with 100 samples, 500 Adam calls, constant learning rate
`5e-4`, seed 101, and one unpartitioned local-energy evaluation over all 20,000
connected configurations per step. The EKAN grids remain fixed. There is no
retry, resume, repair, chunking, hidden CPU fallback, or post-checkpoint
evaluation.

The runner flushes every training row, records step and wall time, writes the
protocol/result/checkpoint, and the analysis script exports energy-per-site and
step-time figures in SVG, PDF, PNG, and TIFF.

CPU verification:

```sh
CUDA_VISIBLE_DEVICES='' ../../../Env/TKANQS/bin/python -B -m pytest \
  -p no:cacheprovider tests -q
```

GPU launch (only after review):

```sh
CUDA_VISIBLE_DEVICES=0 ../../../Env/TKANQS/bin/python -B run_experiment.py \
  --output results/layernorm_ekan_unconstrained_l10_h128_s100_t500_seed101_no_chunk_20260826
../../../Env/TKANQS/bin/python -B analyze_results.py \
  --run-dir results/layernorm_ekan_unconstrained_l10_h128_s100_t500_seed101_no_chunk_20260826
```
