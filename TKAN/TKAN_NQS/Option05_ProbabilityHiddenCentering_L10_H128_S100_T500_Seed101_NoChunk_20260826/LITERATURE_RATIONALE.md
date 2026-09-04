# Literature rationale and mathematical boundary

## Primary-source motivation

Ba, Kiros, and Hinton, *Layer Normalization*,
[arXiv:1607.06450](https://arxiv.org/html/1607.06450), compute per-case mean
and variance across units and show that LayerNorm can stabilize recurrent
hidden dynamics without batch-dependent statistics.

Jreissaty et al., *Entanglement and optimization within autoregressive neural
quantum states*,
[arXiv:2509.12365v3](https://arxiv.org/html/2509.12365v3), show that output
normalization and initialization scale can strongly affect fluctuations,
entanglement, and VMC convergence in autoregressive NQS.

The evidence is not one-sided. Zhang and Sennrich, *Root Mean Square Layer
Normalization*, [arXiv:1910.07467](https://arxiv.org/html/1910.07467), remove
the re-centering operation and report performance comparable to LayerNorm on
multiple tasks, arguing that centering can be dispensable.

## Exact intervention

For each sample and site,

```text
mu(h) = mean_j h_j
h_gamma = h - gamma * mu(h)
probability_logits = Dense2(h_gamma)
```

`gamma` is one trainable scalar initialized to zero. The mean is taken over the
feature axis independently for every sample, so the arm introduces no batch
composition dependence. The phase head continues to receive the raw hidden
vector.

## Why this is not LayerNorm

LayerNorm re-centers and divides by a per-case standard deviation, normally on
preactivations inside the recurrent computation, and includes learned gain and
bias. This arm subtracts only a learned fraction of the hidden mean immediately
before the probability readout. It cannot stabilize the hidden state passed to
later lattice sites and must not be described as LayerNorm.

## Reparameterization limitation

Writing

```text
C_gamma = I - (gamma/H) 11^T
logits = h C_gamma W + b,
```

`C_gamma` is invertible whenever `gamma != 1`. Therefore a trainable output
matrix can absorb this transformation, and the scalar usually adds no new
variational family. At `gamma=1`, the common hidden direction is removed and
output capacity is reduced. Any benefit should be interpreted as changed
amplitude-readout optimization or conditioning, not increased expressivity.

No primary paper located in the scoped search tests this mean-only readout
centering in an autoregressive NQS. It is a falsifiable TKAN fallback motivated
by the observed positive common hidden mode and residual amplitude error.
