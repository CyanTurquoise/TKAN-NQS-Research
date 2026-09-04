# Option-5 half-strength forget-bias initialization

This copy-on-write arm keeps the complete 60,475-parameter, probability-init
0.12 periodic TKAN winner and changes only the initialized middle gate-bias block
from 1.0 to 0.5. The bias remains trainable. All equations, spatial paths, heads,
Hamiltonian, VMC logic, and bare-model flags are unchanged.

The primary endpoint is last-10 mean energy per site. It must be below
`-0.649075668334961` to beat its parent and below `-0.6533686981201171` to
complete stage 1.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  TKAN/TKAN_NQS/Option05_ForgetBiasInitHalf_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

No GPU experiment is launched by the implementation or test suite.
