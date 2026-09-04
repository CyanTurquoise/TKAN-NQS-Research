# H=128, S=100 two-GPU smoke summary

Run tag: `20260812_073707`

## Scope

This run checks that the unchanged `parityAffect` control and the isolated coupling-conditioned RNN-PINN implementation both execute end to end with hidden size 128 and 100 Monte Carlo samples. The modified objective retains the condition-wise VMC energy estimator and adds:

- the stationary Schrödinger/local-energy variance residual;
- a prototype coupling-derivative residual for `g = J2/J1`.

No DMRG/teacher loss or full projected-response loss is present.

## Static and unit validation

- Isolated RNN-PINN suite: 6 passed.
- Original `parityAffect` suite: 9 passed.
- Python compilation and launcher shell syntax passed.
- Parent source SHA-256 hashes were unchanged.
- No retry, resume, fallback, relaunch, or recovery paths occur outside the watcher.

The physics tests use `L=3`, where the periodic J1-J2 bond set is unambiguous. They cover explicit Hamiltonian rows, `dH/dg = H2`, coupling-row alignment, autoregressive normalization, fixed-state coupling/phase derivatives, mixed theta-g derivatives, exact-enumeration `dE/dg`, and a finite training update.

## Launched jobs

| Physical GPU | Job | Model | Hidden | Samples | Conditions | Status |
|---|---|---|---:|---:|---|---|
| 0 | control | unchanged nearest-neighbor `parityAffect` baseline | 128 | 100 | n/a | completed |
| 1 | modified | isolated coupling-conditioned J1-J2 RNN-PINN | 128 | 100 | `g=0.0, 0.5`, 50 each | completed |

Both per-job watchers terminated with `COMPLETED`, `session_alive=false`, `fatal_count=0`, and the expected result artifact present. Both GPUs returned to 56 MiB used and 0% utilization after completion. No cgroup OOM or OOM-kill event occurred.

## Smoke results

### Unchanged control

- Parameters: 199,428
- Training energy/site after the single smoke step: 0.4591042995
- Evaluation energy/site: 0.4392216069
- Stage time: 12.694 s

### Coupling-conditioned RNN-PINN

- Parameters: 234,805
- VMC/PINN surrogate: -0.3090390861
- Mean training energy/site across conditions: 0.6183540821
- Mean local-energy variance/site: 0.0404495671
- Mean coupling-gradient residual/site: 0.0374575779
- Gradient norm: 0.4434100
- Training-step time: 192.229 s
- Total wall time: 198.214 s

| Coupling `g` | Training energy/site | Evaluation energy/site | Evaluation complex variance/site |
|---:|---:|---:|---:|
| 0.0 | 0.4954117835 | 0.4929096103 | 0.0436313309 |
| 0.5 | 0.7412963510 | 0.7362976670 | 0.0726409296 |

## Verdict and limits

The implementation passes the intended operational smoke gate: both models launch on their assigned GPUs, the nested coupling derivatives remain finite, one complete optimizer/evaluation cycle finishes, and all expected artifacts are produced.

This is not an energy benchmark. The control and modified jobs use different Hamiltonians, and the `L=2` periodic J1-J2 lattice contains torus multiedges. Use `L>=3` for physics comparisons. The smoke artifact's historical `energy_stderr_per_site` field used the complex residual norm; the final evaluator now reports real-energy sampling stderr separately from complex local-energy variance, and that correction is covered by the final unit suite.
