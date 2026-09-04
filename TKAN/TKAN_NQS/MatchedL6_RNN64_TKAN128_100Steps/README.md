# Matched L6 RNN64 versus corrected TKAN128 comparison

This is an isolated fresh-start comparison. Existing `parityAffect`, original
TKAN, and prior TKAN-NQS files are not edited by this experiment.

The corrected TKAN source (`91117202...`) was already present at task start. It
differs from the provenance-locked upstream snapshot by the previously supplied
batch-layout transpose; this comparison records and imports that existing
corrected dependency without modifying it.

## Locked comparison

| field | parityAffect RNN | corrected snake TKAN |
| --- | ---: | ---: |
| lattice | periodic `6 x 6` | periodic `6 x 6` |
| Hamiltonian | `J1=1`, `J2=0` | `J1=1`, `J2=0` |
| seed | `101` | `101` |
| updates | `100` | `100` |
| samples/update | `100` | `100` |
| learning rate | `5e-4` | `5e-4` |
| hidden width | `64` | `128` |
| recurrent structure | four-neighbour `MDPeriodic` | 1-D snake TKAN |
| KAN branches | not applicable | `[0,1,2,3,4]` |
| external features | none (`arm=baseline`) | none |

`L=6` is used because it is the original fresh-start preparation lattice. The
comparison is approximately parameter matched: H64 RNN and five-branch H128
TKAN both contain about 50–53 thousand trainable parameters.

The current TKAN source includes the corrected TensorFlow branch aggregation:

```text
[branches,batch,D] -> transpose -> [batch,branches,D] -> flatten
```

The new tests independently verify multi-branch batch isolation.

## Commands

From this directory:

```sh
export KERAS_BACKEND=tensorflow
../../Env/TKANQS/bin/python -B -m pytest -p no:cacheprovider tests -q
./scripts/run_comparison.sh matched_l6_seed101_100steps
```

The launcher assigns RNN to host GPU 0 and TKAN to host GPU 1. Each arm writes
its complete 100-row training CSV, log, protocol, result, and checkpoint.

After the runs finish, `analyze_results.py` creates the comparison report,
numeric summary, and SVG/PDF/TIFF/PNG energy figures under `analysis-output/`.
