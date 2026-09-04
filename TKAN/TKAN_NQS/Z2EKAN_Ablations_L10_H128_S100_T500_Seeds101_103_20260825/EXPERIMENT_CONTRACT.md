# Z2-EKAN 500-step ablation contract

This experiment is isolated from every prior source and result directory. It
uses the previous complete-batch VMC protocol unchanged except that training is
extended from 200 to 500 updates.

## Locked common setup

- periodic square Heisenberg model, `L=10`, `J1=1`, `J2=0`;
- hidden width `H=128`;
- 100 on-policy samples per update;
- 500 Adam updates at learning rate `5e-4`;
- seeds 101, 102, and 103;
- fixed spline grids and no adaptive grid refit;
- all 100 samples and all 200 bonds evaluated together as 20,000 connected
  configurations in one model-scoring call;
- elementwise gradient clipping to `[-10,10]`, matching the former protocol;
- no final evaluation, restart, retry, or automatic repair.

## Arms

1. `original_bspline_1branch`: literal one-branch `2->2` B-spline TKAN-NQS.
2. `z2_1branch_dropin`: one `2->2` EKAN branch; surrounding recurrence free.
3. `z2_1branch_full`: one `2->2` EKAN branch; full recurrent/head Z2 projection.
4. `z2_5branch_full`: former five-branch `4->8` full-Z2 model.
5. `z2_5branch_layernorm`: arm 4 plus trainable pair-tied Z2 LayerNorm between
   lift and spline basis.
6. `z2_5branch_pure_basis`: arm 4 with permutation-equivariant
   `[B(x),SiLU(x)]` features instead of `x*[B(x),SiLU(x)]`.
7. `z2_5branch_marshall`: arm 4 plus the fixed bipartite Marshall phase
   `(-1)^(N_down on A)` and a learned phase correction.

## Questions and decision rules

The primary metric is the mean energy per site over updates 491-500. The paired
unit is the seed. Training rows are not independent replicates.

- Initialization/sign hypothesis: compare `z2_5branch_marshall` with
  `z2_5branch_full`; require lower first-10 energy, a larger nonzero centered
  local-energy/loss signal away from the near-eigenstate start, and a primary
  improvement.
- Normalization hypothesis: compare `z2_5branch_layernorm` with arm 4.
- Input-multiplication hypothesis: compare `z2_5branch_pure_basis` with arm 4.
- Branch-shape hypothesis: compare the one-branch Z2 arms with arm 4 and with
  the literal B-spline control.
- Symmetry-consistency hypothesis: compare `z2_1branch_full` with
  `z2_1branch_dropin`, while reporting their effective capacities.
- Budget hypothesis: inspect slopes over updates 401-500 and threshold-crossing
  times; a clearly negative late slope means the 500-step endpoint is still not
  converged.

A mechanism is called supported within this finite budget only when its paired
mean primary improvement is at least `0.05/site`, at least two of three seeds
improve, and the corresponding early/structural diagnostic changes in the
predicted direction. It is called unsupported when the improvement is smaller
than `0.02/site` or at most one seed improves. Intermediate cases remain
inconclusive. Exact sign-flip tests, exhaustive bootstrap intervals, effect
sizes, and Holm-adjusted p-values are reported, but `n=3` cannot support a broad
population claim.
