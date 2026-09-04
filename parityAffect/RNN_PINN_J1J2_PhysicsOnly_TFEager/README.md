# Isolated coupling-conditioned RNN-PINN for square J1-J2

This subfolder is an isolated modification of the surrounding `parityAffect`
model. The parent implementation is not imported or modified by the RNN-PINN
worker.

## Implemented scope

- Periodic square-lattice spin-1/2 Hamiltonian
  `H(g) = H1 + g H2`, with `J1=1` and physical input `g=J2/J1`.
- Both square-lattice diagonal directions are included in `H2`.
- The original `MDPeriodic` recurrence and separate amplitude/phase heads are
  retained.
- A normalized coupling embedding is repeated at every autoregressive site and
  enters the stored recurrent state through a residual coupling adapter.
- The modified phase head is linear rather than `softsign`-bounded because the
  TensorFlow 2.21 `SoftsignGrad` operation has no registered second derivative.
- Born sampling uses the same `log_softmax` probabilities returned by scoring.
- VMC energy remains the primary covariance-gradient objective.
- The stationary PINN residual is

  ```text
  L_var = E_p |E_loc - E|^2.
  ```

- The prototype coupling-gradient PINN residual is

  ```text
  L_diff = E_p |d_g E_loc at fixed spin - d_g E|^2,
  d_g E = <H2> + 2 Re <conj(d_g log psi) (E_loc - E)>.
  ```

- Both PINN objectives include the fixed-sample path derivative and the Born
  score-function contribution. Coupling groups are centered and reduced
  separately.
- There is no DMRG/TN data interface or DMRG loss.
- The full gauge-projected response estimator is not part of this prototype.

The model/training/runner code is intentionally direct: it contains no retry,
resume, recovery, fallback, memory-guard, or automatic relaunch paths. The
watcher alone handles missing/late artifacts and stopped sessions.

## Files

- `model.py`: coupling-conditioned periodic autoregressive RNN.
- `physics.py`: `H1 + g H2` and analytic `dH/dg = H2` local estimators.
- `train.py`: VMC, energy-variance PINN, and prototype coupling-gradient PINN
  surrogates.
- `evaluate.py`: condition-resolved energy and complex variance.
- `run_experiment.py`: one isolated training/evaluation run.
- `tests/test_pinn.py`: normalization, batch independence, explicit `L=3`
  Hamiltonian rows, coupling derivatives, and a mixed-derivative train step.
- `watch_smoke.py`: per-job GPU/session watcher.
- `scripts/launch_h128_s100_smoke.sh`: GPU 0 original control and GPU 1
  RNN-PINN smoke launcher.

## Verification

```sh
MPLCONFIGDIR=/tmp/matplotlib \
/path/to/envLists/TF/bin/python -m pytest tests -q
```

The requested H=128, 100-sample two-GPU smoke is launched with:

```sh
./scripts/launch_h128_s100_smoke.sh <run_tag>
```

GPU 0 runs the unchanged parent `parityAffect` baseline at `L=2`; GPU 1 runs
this J1-J2 RNN-PINN at `L=2`, with 50 samples at `g=0.0` and 50 samples at
`g=0.5` in one 100-sample update. Each worker has a separate watcher. This is
an operational smoke test, not a scientifically matched energy comparison,
because the unchanged control retains its original nearest-neighbour
Hamiltonian. Hamiltonian correctness is tested independently at `L=3`, where
the periodic J2 bonds are not the multiedges that occur on an `L=2` torus.
