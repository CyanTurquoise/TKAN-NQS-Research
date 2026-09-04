# Seven structural TKAN-NQS options

This isolated experiment compares seven ordered TKAN-NQS structural options on
the periodic `10 x 10` square-lattice Heisenberg model. Every option uses H128,
100 autoregressive samples per update, 200 updates, Adam at `5e-4`, seed 101,
energy-sample chunks of two, and bond chunks of 32.

The options run in this fixed order:

1. `option_01_independent_init`
2. `option_02_wide_spline`
3. `option_03_sine_phase_head`
4. `option_04_shallow_sine`
5. `option_05_wide_sine`
6. `option_06_hybrid`
7. `option_07_deep_sine`

`train.py` and `physics.py` are exact copies of the shared `parityAffect` VMC
and square-Heisenberg paths. The sampler, wavefunction contract, Hamiltonian,
and covariance-gradient estimator are unchanged. Only the model structure
selected by the option ID differs.

Run all options sequentially on visible GPU 0:

```sh
sh scripts/run_all_sequential.sh l10_h128_s100_t200_seed101
```

Each option writes `protocol.json` before training. A successful 200-step run
then writes `training.csv`, `checkpoint/model*`, and `result.json`, followed by
its per-option training figure. There is no final evaluation, retry, resume, or
fallback path. The next option begins only after both training and plotting for
the previous option succeed.

`verify_sources.py` records and verifies the original `parityAffect` model,
physics, and training sources plus the current corrected multi-branch TKAN
source. The corrected TKAN dependency is explicitly not represented as a
pristine-upstream source.
