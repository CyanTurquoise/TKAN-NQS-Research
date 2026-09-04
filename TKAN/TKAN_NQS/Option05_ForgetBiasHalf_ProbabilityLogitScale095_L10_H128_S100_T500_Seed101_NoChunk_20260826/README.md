# Half-bias TKAN with fixed probability-logit scale 0.95

This copy-on-write arm inherits the completed 60,475-parameter half-forget-bias
winner and overrides only `_site_logits`:

```python
return 0.95 * probability_head(hidden)
```

Both ancestral sampling and prescribed-configuration scoring call this method.
The phase path and every trainable variable are unchanged. The primary endpoint
must be below `-0.649488410949707` to beat its parent and below
`-0.6533686981201171` to complete stage 1.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  -p no:cacheprovider \
  TKAN/TKAN_NQS/Option05_ForgetBiasHalf_ProbabilityLogitScale095_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

No GPU experiment is launched by the implementation or tests.
