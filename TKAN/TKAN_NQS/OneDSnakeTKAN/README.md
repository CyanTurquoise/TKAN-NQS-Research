# One-dimensional snake TKAN neural quantum state

> **Publication audit note (2026-09-05):** claims below that the referenced
> `OriginalModel/tkan/tkan.py` remains byte-identical upstream are stale. The
> live file contains the documented batch-major multi-branch correction. The
> OneDSnake implementation and its own test/result boundaries remain as
> recorded.

This directory is an isolated copy-on-write implementation. No file in
`parityAffect/` or `TKAN/OriginalModel/` is modified.

## Scientific contract

- The neural state uses the authors' unchanged TensorFlow `TKANCell` recurrence.
- Exactly one RKAN/KAN branch is used. Its input and recurrent-state widths are
  explicitly fixed to two.
- The `L x L` lattice is serialized in the same y-major snake order previously
  used by `parityAffect`, while returned configurations retain flat index
  `x*L+y`.
- The first TKAN input is a zero two-vector. Every later input is the one-hot
  encoding of the preceding spin in snake order.
- Separate `Dense(2)` probability and phase heads preserve
  `log Psi = 0.5 log P + i theta`.
- There is no parity feature, physics adapter, Marshall sign, U(1) mask, C4v
  averaging, coupling conditioning, symmetry projection, or other external
  information in the model.
- `train.py` and `evaluate.py` are byte-identical copies of the corresponding
  `parityAffect` files.
- The Hamiltonian interface remains
  `hamiltonian(model, samples, original_log_amplitudes)` for both systems.

The one-branch restriction is intentional. The unmodified upstream TensorFlow
implementation is batch-independent for one branch; its multi-branch stacking
layout mixes batch examples before aggregation. Correcting that layout would
modify the TKAN core and is outside this minimal replacement.

## Requested tests

Both requested runs use:

| field | value |
| --- | ---: |
| lattice | periodic `10 x 10` |
| hidden width | `128` |
| train samples/update | `100` |
| energy sample chunk | `2` |
| bond chunk | `32` |
| learning rate | `5e-5` |
| final evaluation samples | `10,000` |
| evaluation chunk | `20` |
| seed | `101` |
| small-test steps | `10` |

The former L10 transfer stage used 52,208 steps. Ten steps are used here because
the requested runs are integration tests, not replacement production training.
The protocol records both numbers.

The systems are:

1. nearest-neighbour square-lattice Heisenberg, `J1=1`;
2. full-plaquette square-lattice J1-J2, `J1=1`, `J2/J1=0.5`, with both diagonal
   orientations.

## Environment and verification

From this directory:

```sh
export KERAS_BACKEND=tensorflow
../../Env/TKANQS/bin/python -B -m pytest -p no:cacheprovider tests -q
../../Env/TKANQS/bin/python -B verify_original_sources.py
CUDA_VISIBLE_DEVICES=0 ../../Env/TKANQS/bin/python -B gpu_smoke.py
```

Run both L10 tests concurrently, one model per GPU:

```sh
./scripts/run_requested_experiments.sh <run_tag>
```

The launcher writes separate `run.log`, `training.csv`, `evaluation.csv`,
`protocol.json`, `result.json`, and checkpoints beneath `results/<run_tag>/`.

Generate the energy figure after both runs finish:

```sh
/path/to/envLists/TF/bin/python -B plot_energy.py \
  --run-root results/<run_tag>
```

## Provenance

`TKANCell` is imported from the provenance-locked original TKAN 0.4.3 package.
Its source SHA-256 is
`8e82d5655eb709e2b354c45ebc81f3c26d0f7a7a4a2bed486a6f7c0cf5ceaed5`.
The upstream TKAN and KAN dependency are CC BY-NC-SA 4.0. Their original license
and attribution remain in `TKAN/OriginalModel/`.

`original_source_hashes.json` and `verify_original_sources.py` prove that the
authoritative old files remain byte-identical.
