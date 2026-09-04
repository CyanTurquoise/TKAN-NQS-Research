# Option 5 candidate-KAN scalar initialization at 0.08

This copy-on-write experiment derives from the current bare TKAN winner with the
0.12x probability-head initialization and the 0.5 forget-gate bias. It changes
only the initial value of the existing trainable `candidate_kan_scale` scalar
from 0 to 0.08. The independent `kan_cell_write_scale` remains trainable and
starts at exactly zero.

Locked setup: periodic 10x10 nearest-neighbour antiferromagnetic Heisenberg
model, H=128, 100 samples, 500 calls, Adam at a constant 5e-4, full-batch local
energy over all 20,000 connected configurations per call, no chunking, and no
Marshall, U(1), C4v, spin-parity, or global-spin-flip constraint.

The CPU contract suite is:

```sh
PYTHONDONTWRITEBYTECODE=1 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  -m pytest -q tests/test_candidate_scale_init.py -p no:cacheprovider
```

The intended single-GPU launch is:

```sh
CUDA_VISIBLE_DEVICES=0 /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  run_experiment.py \
  --output results/option05_candidate_kan_scale_init_008_l10_h128_s100_t500_seed101_no_chunk_20260826
```

No GPU run is performed by the contract suite.
