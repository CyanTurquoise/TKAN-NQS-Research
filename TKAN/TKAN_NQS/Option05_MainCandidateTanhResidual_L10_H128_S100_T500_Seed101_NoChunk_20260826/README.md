# Half-bias TKAN with a signed main-candidate residual

This copy-on-write arm preserves the completed 60,475-parameter half-forget-bias
winner and adds one zero-initialized scalar `eta`:

```python
z = candidate_logit + candidate_kan_scale * kan_logit
candidate = tf.sigmoid(z)
cell_state += eta * input_gate * tf.tanh(z)
```

The existing signed KAN write `beta * input_gate * tanh(kan_logit)` remains.
At initialization, eta is exactly zero, all common tensors equal the parent, and
the full wavefunction and sampling distribution are unchanged. The model has
60,476 trainable parameters, 132 more than bare Moss.

CPU verification:

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python -m pytest \
  -p no:cacheprovider \
  TKAN/TKAN_NQS/Option05_MainCandidateTanhResidual_L10_H128_S100_T500_Seed101_NoChunk_20260826/tests -q
```

Locked GPU launch command, to be used only after review:

```bash
CUDA_VISIBLE_DEVICES=0 \
  /path/to/TKAN/TKAN/Env/TKANQS/bin/python \
  TKAN/TKAN_NQS/Option05_MainCandidateTanhResidual_L10_H128_S100_T500_Seed101_NoChunk_20260826/run_experiment.py \
  --output TKAN/TKAN_NQS/Option05_MainCandidateTanhResidual_L10_H128_S100_T500_Seed101_NoChunk_20260826/results/option05_main_candidate_tanh_residual_l10_h128_s100_t500_seed101_no_chunk_20260826
```

The runner requires exactly one visible GPU and provides no CPU fallback, retry,
resume, chunking, or silent repair path.
