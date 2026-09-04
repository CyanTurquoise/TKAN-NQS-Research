# Near-60K SineGRU GPU comparison

This suite tests two isolated parameter-matched options under the former
periodic Heisenberg protocol:

| Variant | H | D | Parameters |
| --- | ---: | ---: | ---: |
| `branch_d12` | 64 | 12 | 59,880 |
| `hidden_h66` | 66 | 8 | 59,832 |

Both use L=10, 100 samples/update, 500 Adam updates, learning rate `5e-4`, seed
101, a learned complex phase, full-batch 200-bond local energy, and no
Marshall/U(1)/C4v/parity or gradient/probability clipping.

Training is performed sequentially on physical GPU 1 for timing comparability.
The analyzer generates standalone energy curves, a parent/options comparison,
and a training-time comparison in PDF, SVG, and 600-DPI PNG formats.
