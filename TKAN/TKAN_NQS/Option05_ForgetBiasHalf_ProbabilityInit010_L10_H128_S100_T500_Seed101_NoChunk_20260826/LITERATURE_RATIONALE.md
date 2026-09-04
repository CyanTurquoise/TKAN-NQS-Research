# Literature and interaction rationale

The probability-scale factor was screened before the forget-bias intervention:
`0.12` gave the best last-10 energy and `0.10` was second. The completed
half-forget-bias arm then improved the `0.12` parent. Because initialization and
memory retention jointly determine early conditional probabilities and
gradients, the earlier one-factor optimum need not remain optimal after the
forget-bias change.

Jreissaty et al., *Entanglement and optimization within autoregressive neural
quantum states*,
[arXiv:2509.12365v3](https://arxiv.org/html/2509.12365v3), demonstrate that
autoregressive-NQS output normalization and initialization scale can strongly
affect fluctuations, entanglement, and VMC convergence.

Generic LSTM studies motivate positive forget biases, while no scoped primary
recurrent-NQS paper establishes a universal `0.5` bias or predicts its
interaction with a probability-head scale. Therefore this arm is an empirical
factorial follow-up, not a paper reproduction.

Only the initialized probability kernel changes:

```text
parent:      probability_kernel = 0.12 * Glorot_kernel
interaction: probability_kernel = 0.10 * Glorot_kernel
```

The middle packed gate-bias block remains exactly `+0.5`; all other initialized
variables and all equations remain identical. Parameter count and variational
family are unchanged. Any difference must be interpreted as an optimization
interaction within this one-seed finite-budget protocol.
