# Option 5 main-gate Gaussian initialization

This copy-on-write experiment derives from the live bare TKAN winner with the
0.12x probability-head initialization. It changes only the initial values of
the packed main input and recurrent gate kernels to deterministic iid Gaussian
draws with standard deviation 0.08.

Locked setup: periodic 10x10 nearest-neighbour antiferromagnetic Heisenberg
model, H=128, 100 samples, 500 calls, Adam at a constant 5e-4, full-batch local
energy over all 20,000 connected configurations per call, no chunking, and no
Marshall, U(1), C4v, spin-parity, or global-spin-flip constraint.

The CPU contract suite is:

```sh
PYTHONDONTWRITEBYTECODE=1 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  -m pytest -q tests/test_main_gate_gaussian.py -p no:cacheprovider
```

The intended single-GPU launch is:

```sh
CUDA_VISIBLE_DEVICES=0 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  run_experiment.py \
  --output results/option05_main_gate_gaussian_init_sigma008_l10_h128_s100_t500_seed101_no_chunk_20260826
```

No GPU run is performed by the contract suite.
