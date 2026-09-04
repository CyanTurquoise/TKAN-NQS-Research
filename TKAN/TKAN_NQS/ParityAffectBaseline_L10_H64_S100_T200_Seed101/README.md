# parityAffect L10 H64 fresh baseline control

This isolated runner evaluates the unchanged `parityAffect` baseline RNN under
the protocol requested for the missing L10 control. It does not edit or copy the
original `parityAffect` implementation; the runner imports and verifies the
original model, Hamiltonian, and VMC training sources by SHA-256.

## Locked protocol

| field | value |
| --- | ---: |
| model arm | `baseline` (no parity adapter/features) |
| lattice | periodic `10 x 10` |
| Hamiltonian | nearest-neighbour square Heisenberg, `J1=1`, `J2=0` |
| hidden width | `64` |
| seed | `101` |
| optimizer | Adam |
| learning rate | `5e-4`, constant |
| samples/update | `100` |
| optimizer updates | `200` |
| energy-sample chunk | `2` (50 chunks/update) |
| bond chunk | `32` |
| Marshall sign | off |
| U(1) constraint | off |
| C4v averaging | off |

The energy logged at row/step 1 is sampled immediately before update 1. Thus,
row 200 measures the state after 199 completed updates; the saved checkpoint is
the state after update 200.

## Commands

```sh
CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/parityaffect-mpl \
  /path/to/envLists/TF/bin/python -u -B run_experiment.py \
  --output results/l10_h64_s100_t200_seed101_20260821

/path/to/envLists/TF/bin/python -B analyze_results.py \
  --run-dir results/l10_h64_s100_t200_seed101_20260821
```

The run directory contains the exact protocol, 200-row training curve, result
JSON, checkpoint, and console log. `analysis-output/` contains the requested
energy-versus-step figure, runtime figure, exact numeric summary, and analysis
notes.
