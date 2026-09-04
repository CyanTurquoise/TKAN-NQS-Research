# Option-5 vector KAN cell-write scale

This copy-on-write arm reconstructs the completed half-forget-bias winner and
replaces its zero-initialized scalar signed-write strength with a zero-initialized
H=128 vector. The scalar is absent, not retained as a hidden nontrainable value.

```python
cell_state += beta_vector * input_gate * tf.tanh(kan_logit)
```

The model has 60,602 trainable parameters: 127 above its parent and 258 above
Moss. The primary endpoint must be below `-0.649488410949707` to beat the parent
and below `-0.6533686981201171` to complete stage 1.

No GPU experiment is launched by the implementation or tests.
