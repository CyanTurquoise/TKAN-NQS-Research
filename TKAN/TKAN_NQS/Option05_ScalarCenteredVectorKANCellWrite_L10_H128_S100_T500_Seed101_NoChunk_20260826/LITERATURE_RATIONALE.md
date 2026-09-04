# Literature and evidence boundary: scalar plus centered-vector beta

## Local evidence

The completed half-forget-bias parent learned scalar beta
`0.10609189420938492` and reached last-10 energy/site
`-0.649488410949707`. Replacing that coordinate with a free zero-initialized
H-vector produced last-10 `-0.6482671279907226`: it failed the endpoint despite
crossing Moss transiently at its step-493 best `-0.6548522186279296`. Its final
beta mean was only `0.01757522`, while its centered component had L2
`0.23516145`; the last-10 row standard deviation also rose from `0.00248980` in
the scalar parent to `0.00402027`.

A read-only 100-sample probe of the trained scalar checkpoint represented beta
as a uniform H-vector without changing the function. Its channel gradients had
sum `0.38493574`, standard deviation `0.03683662`, range
`[-0.10728875, 0.17605986]`, and equal positive and negative fractions. This
shows a common direction and heterogeneous directions in the local checkpoint;
it does not predict that either direction will improve 500-step VMC training.

The proposed coordinates are

```text
beta_eff_j = beta_scalar + d_j - mean(d)
```

For effective-channel gradient `g_j`, automatic differentiation gives

```text
dL / d beta_scalar = sum_j g_j
dL / d d_j = g_j - mean(g)
```

Thus the validated scalar has the coherent common-gradient direction, while
the deviation tensor receives only centered gradients. The effective family is
the same H-dimensional family as a free vector: an arbitrary vector `v` is
recovered with `beta_scalar = mean(v)` and `d = v - mean(v)`. Raw `d` has a
gauge-null constant direction because centering removes uniform shifts; this is
recorded as a limitation, not hidden by an extra constrained variable.

## Literature boundary

TKAN uses vector-valued gates and hidden/cell states
([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)). GRU-KAN places KAN
content in recurrent candidate updates
([doi:10.32604/ee.2025.075298](https://doi.org/10.32604/ee.2025.075298)), and
KARN introduces spline/basis content into recurrent updates
([doi:10.1016/j.egyr.2024.12.038](https://doi.org/10.1016/j.egyr.2024.12.038)).
ReZero directly supports zero-initialized scalar residual strengths as an
optimization device
([arXiv:2003.04887](https://arxiv.org/abs/2003.04887)).

None of these sources tests the present scalar-plus-centered-deviation equation,
autoregressive Heisenberg NQS training, or a claim that this reparameterization
reduces stochastic endpoint variance. The arm is justified only as a final,
one-factor optimization test after the free-vector endpoint failure. A loss or
noisy endpoint is a stop result for this beta family, not evidence for width,
initialization, symmetry, sampling, or learning-rate sweeps.
