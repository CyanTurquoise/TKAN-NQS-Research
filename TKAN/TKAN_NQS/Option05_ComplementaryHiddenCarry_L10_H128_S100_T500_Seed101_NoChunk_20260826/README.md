# Option-5 complementary hidden carry

This copy-on-write arm reconstructs the half-bias winner and adds one
zero-initialized scalar:

```python
hidden = output_gate * tf.tanh(cell_state)
hidden += rho * (1.0 - output_gate) * previous_hidden
```

It has 60,476 parameters: one above the parent and 132 above Moss. The runner
locks the half-parent and failed `output_gate`-routed shortcut artifacts, retains
the matched L10/H128/S100/T500/5e-4/seed-101 full-batch protocol, disables
Marshall sign and all symmetries, and records rho, carry/main RMS, and output-gate
mean. Implementation and tests launch no GPU training.
