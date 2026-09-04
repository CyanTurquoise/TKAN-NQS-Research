# parityAffect

This folder contains a lean comparison of deterministic checkerboard and stripe
features in an unconstrained complex periodic RNN. It does not import or modify
any other experiment folder.

## Scientific contract

- Periodic square-lattice antiferromagnetic Heisenberg model, `J=1`.
- Original `MDPeriodic` recurrent cell and original `Dense(2)` probability readout.
- Hidden-state width `H=128`.
- A second `Dense(2)` head learns an unrestricted configuration-dependent phase.
- Marshall sign is not supplied; the phase head must learn the sign/phase structure.
- No U(1) magnetization restriction.
- No C4v or other lattice-symmetry averaging.
- 100 samples per optimizer update and 10,000 streamed evaluation samples.
- Original one-third L6-to-L32 step schedule.

The autoregressive probability head samples `P(s)=|psi(s)|^2`, while the phase
head supplies

```text
log psi(s) = 0.5 log P(s) + i theta(s).
```

This is an unconstrained H=128 baseline-derived feature experiment. It is not an
exact numerical reproduction of the constrained published H=256 model.

## Arms

One implementation serves all arms:

| Arm | Adapter | Adapter input |
| --- | --- | --- |
| `baseline` | absent | none |
| `zero` | present | `(0, 0, 0)` |
| `neel` | present | `(eta_neel, 0, 0)` |
| `stripe` | present | `(0, eta_x, eta_y)` |

The deterministic features are

```text
eta_neel = (-1)^(x+y)
eta_x    = (-1)^x
eta_y    = (-1)^y
```

The complex H=128 baseline has 199,428 parameters. The zero, Neel, and stripe
arms each have 235,697 parameters. Therefore `neel-zero` and `stripe-zero` isolate feature
content at fixed capacity, while `zero-baseline` measures adapter capacity.

## Files

- `model.py`: complex periodic autoregressive RNN and three-channel residual adapter.
- `physics.py`: periodic square bonds and original-basis local energy.
- `train.py`: VMC covariance-gradient update.
- `evaluate.py`: streamed energy mean, standard deviation, and standard error.
- `protocol.py`: former-test hyperparameters and the L6-to-L32 schedule.
- `run_experiment.py`: direct in-process transfer and evaluation loop.
- `run_stage.py`: one model/seed/lattice training and evaluation process.
- `orchestrate_transfer.py`: two-GPU checkpoint-transfer controller.
- `watch_transfer.py`: read-only progress, RAM, and GPU reporter.
- `scripts/launch_transfer.sh`: detached training and watcher launcher.
- `tests/test_smoke.py`: external verification; it is not part of the runtime.

There is no open-boundary model, U(1) mask, C4v branch, Marshall-sign branch,
generic feature registry, MoE router, retry/resume logic, memory guard, early
stopping, checkpoint-integrity layer, or configuration-validation layer.

## Verification

```sh
/path/to/envLists/TF/bin/python -m pytest tests -q
```

A one-step end-to-end run for all arms is:

```sh
/path/to/envLists/TF/bin/python run_experiment.py \
  --sizes 2 --steps 1 --samples 4 --eval-samples 4 --eval-chunk 4 \
  --units 4 --adapter-hidden 5 --seeds 991 --output results/smoke
```

The full default command uses H=128, seeds 101-105, all four arms, the complete
L6-to-L32 schedule, and 10,000 evaluation samples at every size:

```sh
/path/to/envLists/TF/bin/python run_experiment.py
```

The command writes per-chain training CSVs, per-chain evaluation CSVs, combined
CSV/JSON results, and one TensorFlow checkpoint after every lattice size.

## Process-isolated transfer run

The full controller preserves the former test hyperparameters except for the
intentional parameter-count difference of the three-feature adapter:

| setting | value |
| --- | --- |
| arms | `baseline`, `zero`, `neel`, `stripe` |
| seeds | `101` through `105` |
| hidden width | `128` |
| adapter hidden width | `139` |
| lattice path | `6,8,10,12,14,16,18,20,24,28,32` |
| samples/update | `100` |
| energy chunks/update | `50` |
| L6 learning rate | `5e-4` with the former paper decay |
| transfer learning rate | `5e-5` |
| evaluation samples | `10,000` per lattice |
| constraints | complex; no Marshall, U(1), or C4v |

Every lattice runs in a fresh TensorFlow child. The next lattice restores the
preceding model checkpoint and starts a fresh Adam optimizer. GPU 0 runs
`neel` and then `stripe`; GPU 1 runs `zero` and then `baseline`.

Launch the full run and its watcher in detached tmux sessions:

```sh
./scripts/launch_transfer.sh <run_tag>
```

Run the one-update `neel`/`zero` L6-to-L8 process-isolation smoke instead:

```sh
./scripts/launch_transfer.sh <run_tag> --smoke
```

The run directory contains `protocol.json`, per-stage training curves and JSON
results, per-arm checkpoints, GPU worker logs, combined CSV/JSON results,
`summary.md`, and `watcher.log`.

By default the watcher uses the same mail route as the former test:

- sender: `PRIVATE_SENDER_EMAIL`;
- recipient: `PRIVATE_RECIPIENT_EMAIL`;
- transport: `mutt` with the private `/path/to/private-mutt-config` configuration;
- notifications: initial and three-hour operational reports, first available
  energy, warning/error state changes, and final completion;
- comparison: exact completed `neel`/`zero` matches against the former
  10,000-sample seed-101 evaluations at L6-L20, reported as
  `current - former` (negative is better).

The former comparison is descriptive because the current three-feature adapter
has 235,697 parameters and the former feature adapter has 237,087. The
`baseline` and `stripe` arms and seeds 102-105 have no exact former counterpart.

The mail authorization code is not copied into this folder. Set
`PARITY_AFFECT_WATCH_MODE=--local-only` to disable delivery while keeping local
reports. `watch_transfer.py --once` also renders one local report without
sending mail. The watcher does not alter training. There are no resume paths,
periodic safety checkpoints, memory-triggered actions, or automatic recovery
behavior.
