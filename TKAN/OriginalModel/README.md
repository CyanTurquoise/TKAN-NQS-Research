# Original TKAN model

> **Publication audit correction (2026-09-05):** the live
> `tkan/tkan.py` hashes to
> `91117202c836552eb6393f56e6c496d42b0ec492e1cc1c3770e642de47516316`
> and contains the later batch-major multi-branch transpose correction. The
> historical byte-identity statement below describes the earlier imported
> snapshot and is no longer true for the live file. Treat this copy as a
> corrected derivative.

This directory is the provenance-locked baseline for the first project step.
It contains the paper authors' original Keras TKAN `0.4.3` implementation,
not an autoregressive neural quantum state yet.

## What is implemented

`tkan.TKAN` is a Keras recurrent layer whose state is

```text
(global hidden h, global cell c, RKAN substate 1, ..., RKAN substate L).
```

At every sequence step, each RKAN branch combines the current input with its
own previous substate, applies a learnable B-spline KAN layer, and updates that
substate. The current outputs of all branches are concatenated to form the
LSTM-style output gate. The input, forget, and candidate gates retain the
original TKAN/LSTM construction. This parallel recurrent-KAN memory is the
novel TKAN structure that a later NQS adaptation must preserve.

The model source in `tkan/tkan.py` is byte-identical to all three checked
upstream representations: PyPI `tkan==0.4.3`, GitHub `main` at the pinned
commit in `PROVENANCE.md`, and the authors' downloaded wheel.

## Run it

From the workspace root:

```bash
source TKAN/Env/TKANQS/bin/activate
export KERAS_BACKEND=tensorflow
python TKAN/OriginalModel/examples/smoke_test.py
python TKAN/OriginalModel/examples/multi_gpu_smoke_test.py
python -m pytest TKAN/OriginalModel/tests
```

Minimal use:

```python
import keras
from tkan import TKAN

model = keras.Sequential(
    [
        keras.layers.Input(shape=(20, 8)),
        TKAN(
            32,
            sub_kan_configs=[0, 1, 2, 3, 4],
            return_sequences=True,
        ),
    ]
)
```

## Baseline boundary

This directory deliberately has no spin encoding, conditional probability
head, phase head, ancestral sampler, magnetization mask, Hamiltonian, or VMC
loss. Those belong in `TKAN/TKAN_NQS` after the unchanged original baseline is
validated.

Two upstream details are intentionally not repaired here:

1. The TensorFlow call path and generic JAX/Torch path apply different
   transformations to the candidate cell value. The environment selects
   TensorFlow, whose path matches the sigmoid candidate written in paper v4.
2. Upstream records each RKAN substate as size `1` in Keras `state_size`
   metadata, although runtime substates have `sub_kan_output_dim` entries.
   Tests validate runtime tensors. A later NQS cell should fix this explicitly
   in a separate implementation rather than mutate this baseline.

See `DOCUMENT_AUDIT.md` for the three-paper scan and `PROVENANCE.md` for source
and license details.

## License

The vendored upstream implementation is licensed by its authors under
CC BY-NC-SA 4.0. It is noncommercial and share-alike; retain the attribution
and `LICENCE` file when reusing or adapting it.
