# Option-5 H118 versus parityAffect RNN H64

## Analysis question

Under one identical unconstrained L10, 100-sample, 200-step, full-batch protocol,
how do the nearly parameter-matched option-5 TKAN H118 and parityAffect RNN H64
training trajectories compare?

## Evidence boundary

There is one stochastic run per model. The 200 rows are autocorrelated optimizer
states, not independent replicates. No significance test or across-seed confidence
interval is valid.

## Descriptive results

| Model | Parameters | Final E/site | Best E/site | Last-10 mean | Training time (s) | Post-trace s/step |
|---|---:|---:|---:|---:|---:|---:|
| Option 5 TKAN H118 | 49,908 | -0.52556679 | -0.54066437 | -0.52696869 | 38.031 | 0.1702 |
| parityAffect RNN H64 | 50,564 | -0.46941227 | -0.46994667 | -0.46570961 | 72.885 | 0.0495 |

- Parameter difference, TKAN minus RNN: `-656` (-1.297%).
- Final energy difference, TKAN minus RNN: `-0.05615452/site`.
- Last-10 difference, TKAN minus RNN: `-0.06125908/site`.
- Training-time ratio, TKAN/RNN: `0.522x`.

## Trajectory and timing interpretation

- RNN H64 descends faster during the early updates, but its trailing-10 curve
  plateaus near `-0.466/site`. TKAN H118 improves more slowly at first and then
  remains below the RNN trailing-10 curve from approximately step 120 onward.
- TKAN requires `0.1702 s` per post-trace update versus `0.0495 s` for the RNN,
  so the RNN is approximately `3.44x` faster in steady state.
- TKAN's first compiled update is `4.16 s` versus `63.04 s` for the RNN. This
  tracing difference makes TKAN's total 200-step time `1.92x` faster despite its
  slower steady-state updates.
- Extrapolating the measured constant post-trace rates would place the total-time
  crossover near 489 updates; this is a timing projection, not a measured run.

## Claim candidate

- Allowed wording: under this seed-101 finite-budget protocol, the model with the
  lower reported final/tail energy followed the lower observed training trajectory.
- Forbidden wording: either architecture significantly or generally outperforms
  the other across seeds, budgets, system sizes, or symmetry settings.
- Next check: repeat the two-arm comparison over predeclared seeds.
