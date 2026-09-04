# Option-5 output-gated causal hidden shortcut

This copy-on-write arm retains the completed 0.12 probability-init and +0.5
forget-bias winner and adds one zero-initialized scalar at the final hidden
output:

```python
hidden = output_gate * (
    tf.tanh(cell_state) + gamma * previous_hidden
)
```

`previous_hidden` is the parent's existing chain-plus-ordinary-upper hidden
mixture. Every gate, cell, RKAN branch, periodic path, probability head, and
phase head is otherwise unchanged. `gamma=0` makes the complete initial model
exactly equal to the parent.

The model has 60,476 trainable parameters: one above its parent and 132
(`0.218746%`) above Moss. The locked stage-1 setup remains L=10, H=128, 100
samples/step, 500 steps, Adam at `5e-4`, seed 101, full-batch local energy,
periodic square Heisenberg J1=1 and J2=0, with Marshall sign and every symmetry
option disabled.

The runner records energy, timing, checkpoint, final gamma, and a deterministic
100-sample post-training decomposition of main-hidden and shortcut-hidden RMS.
It requires exactly one visible GPU, but implementation and tests launch no GPU
training.
