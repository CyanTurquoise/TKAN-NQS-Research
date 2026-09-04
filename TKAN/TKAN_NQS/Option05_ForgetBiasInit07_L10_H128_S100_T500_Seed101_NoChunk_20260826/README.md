# Option-5 forget-bias 0.7 dose completion

This copy-on-write arm rebuilds the 60,475-parameter probability-init 0.12
periodic TKAN winner directly and changes only `cell.bias[H:2H]` from 1.0 to
0.7. It does not subclass either the 0.5 or zero-bias model. All three completed
dose trajectories/results are locked.

The primary endpoint must be below `-0.649488410949707` to beat the 0.5 winner
and below `-0.6533686981201171` to complete stage 1.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  -p no:cacheprovider \
  TKAN/TKAN_NQS/Option05_ForgetBiasInit07_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

No GPU experiment is launched by the implementation or tests.
