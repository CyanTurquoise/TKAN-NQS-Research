# Moss Square model under the matched L10/H70 protocol

This isolated experiment imports the original `Moss/Square` implementation
without editing or copying its model, Hamiltonian, interaction, symmetry, or
training files.

## Chunk audit

Chunking is not implemented inside `Moss/Square/RNN.py`. The native
`Moss/Square/train.py` optionally chunks local-energy evaluation only when
`config["chunk_size"]` is supplied. Its default is `None`, and the supplied
square scaling launcher only sets `chunk_size=5` for `L >= 32`. Therefore the
native L10 path is unchunked.

This runner explicitly records `chunk_size: null` and calls the Moss vectorized
Hamiltonian once on all 100 samples per optimizer update. For periodic L10 the
Hamiltonian scores `100 samples x 200 bonds = 20,000` connected configurations
in one vectorized wavefunction call. This avoids the 50 statically unrolled
sample-chunk calls seen in `parityAffect`, but it can have a large live GPU
batch. TensorFlow GPU memory growth is enabled before model construction.

The Moss checkout pins TensorFlow `2.17.1`. Its unchanged RNN uses the legacy
`SimpleRNNCell.get_initial_state(..., dtype=...)` interface, so this experiment
sets `TF_USE_LEGACY_KERAS=1` and uses a dedicated environment with `tf-keras`.
The environment uses TensorFlow's `and-cuda` extra for its matching CUDA/cuDNN
runtime. The currently shared TensorFlow 2.21 environments are intentionally
rejected.

## Locked protocol

| field | value |
| --- | ---: |
| source model | unchanged `Moss/Square/RNN.py:periodic_cMDRNNWavefunction` |
| RNN cell | unchanged `MDPeriodic` |
| lattice | periodic `10 x 10` |
| Hamiltonian | square nearest-neighbour AF Heisenberg, `J=+1` |
| hidden width | `70` (60,344 trainable parameters) |
| seed | `101` |
| samples/update | `100` |
| optimizer updates | `200` |
| learning rate | constant Adam `5e-4` |
| chunking | disabled (`None`) |
| gradient clipping | elementwise `[-10, 10]` |
| complex phase head | on |
| Marshall sign | off |
| U(1) magnetization constraint | off |
| C4v averaging | off |

The energy in row `k` is sampled before optimizer update `k`. Row 200 therefore
describes the state after 199 completed updates; the checkpoint is written after
update 200. No independent post-checkpoint evaluation is performed.

## Verification

```sh
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -m pytest tests -q

MPLCONFIGDIR=/tmp/moss-former-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_experiment.py \
  --lattice-size 2 --units 4 --steps 1 --samples 4 \
  --output /tmp/moss_former_protocol_smoke
```

## Full command (not launched during implementation)

Run only after the smoke tests and inside a training-only memory scope:

```sh
CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/moss-former-mpl \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_experiment.py \
  --lattice-size 10 --units 70 --steps 200 --samples 100 \
  --learning-rate 0.0005 --seed 101 \
  --output results/l10_h70_s100_t200_seed101

/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-dir results/l10_h70_s100_t200_seed101
```

The runner writes `protocol.json`, a flushed per-step `training.csv`,
`result.json`, and a TensorFlow checkpoint. The analyzer creates the requested
energy-versus-step and timing figures under `analysis-output/`.
