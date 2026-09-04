# Option 5 candidate-bias initialization at -0.5

This copy-on-write experiment derives from the half-forget-bias bare TKAN
winner. It changes only the initial packed candidate-bias block from zero to
-0.5. The input bias remains zero, the forget bias remains +0.5, the candidate
remains sigmoid, and both KAN candidate/cell-write scales remain trainable and
start at zero.

Locked setup: periodic 10x10 nearest-neighbour antiferromagnetic Heisenberg
model, H=128, 100 samples, 500 calls, Adam at a constant 5e-4, full-batch local
energy over all 20,000 connected configurations per call, no chunking, and no
Marshall, U(1), C4v, spin-parity, or global-spin-flip constraint.

The CPU contract suite is:

```sh
PYTHONDONTWRITEBYTECODE=1 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  -m pytest -q tests/test_candidate_bias.py -p no:cacheprovider
```

The intended single-GPU launch is:

```sh
CUDA_VISIBLE_DEVICES=0 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  run_experiment.py \
  --output results/option05_candidate_bias_init_minus_05_l10_h128_s100_t500_seed101_no_chunk_20260826
```

No GPU run is performed by the contract suite.
