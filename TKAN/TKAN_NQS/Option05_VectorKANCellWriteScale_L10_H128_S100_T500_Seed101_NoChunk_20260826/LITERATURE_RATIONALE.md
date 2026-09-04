# Literature and evidence boundary: vector signed KAN cell write

The scalar signed KAN cell-write route is locally validated. Removing it from the
upper-spin model worsened last-10 energy by `0.007374958038`, and the completed
half-bias winner learned scalar beta `0.1060918942`.

TKAN uses H-dimensional gates and cell content
([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)). GRU-KAN places KAN content
in candidate-state computation
([doi:10.32604/ee.2025.075298](https://doi.org/10.32604/ee.2025.075298)), while
KARN introduces spline/basis content into recurrent updates
([doi:10.1016/j.egyr.2024.12.038](https://doi.org/10.1016/j.egyr.2024.12.038)).
None defines the present per-channel signed residual strength.

A read-only 100-sample VMC probe replaced beta in memory by a uniform 128-vector
at the trained scalar value, preserving the checkpoint function. Its gradient had
standard deviation `0.03683662`, range `[-0.10728875, 0.17605986]`, and exactly
half positive and half negative entries. The summed scalar gradient hides this
channel cancellation.

The warning is substantial: vectorizing the earlier candidate coupling lost
`0.010122402191` energy/site versus its scalar counterpart. This arm is therefore
a single conditional structural probe. It is not a published TKAN equation, and
failure does not justify vector-width or initialization sweeps.
