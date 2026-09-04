# Option-5 scalar plus centered-vector KAN cell write

This copy-on-write arm retains the completed half-forget-bias winner's
zero-initialized scalar signed-write strength and appends one zero-initialized
H=128 deviation vector. The effective per-channel scale exists only as a
transient tensor:

```python
beta_eff = beta_scalar + d - tf.reduce_mean(d)
cell_state += beta_eff * input_gate * tf.tanh(kan_logit)
```

There is no trainable or nontrainable `effective_beta` variable. The scalar
coordinate controls the common direction, while centered `d` controls only
channel differences. At initialization the model is exactly the half-bias
parent. It has 60,603 trainable parameters: 128 above that parent, one above the
failed free-vector-beta control, and 259 above Moss.

The locked stage-1 setup is L=10, H=128, 100 samples/step, 500 steps, Adam at
`5e-4`, seed 101, full-batch local energy, periodic square Heisenberg J1=1 and
J2=0, with Marshall sign and every symmetry option disabled. The primary
endpoint must be below `-0.649488410949707` to beat the parent and below
`-0.6533686981201171` to beat Moss.

The runner records the energy trajectory, timings, checkpoint, scalar beta,
raw deviation, centered deviation, and effective-beta statistics. It verifies
locked parent and failed-vector artifacts before launch and requires exactly one
visible GPU. The implementation and focused tests do not launch training.

An authorized GPU launch can use:

```sh
CUDA_VISIBLE_DEVICES=0 python run_experiment.py \
  --output results/option05_scalar_centered_vector_kan_cell_write_l10_h128_s100_t500_seed101_no_chunk_20260826
```
