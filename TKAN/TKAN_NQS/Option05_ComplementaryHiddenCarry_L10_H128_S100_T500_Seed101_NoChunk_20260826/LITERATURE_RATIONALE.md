# Literature and evidence boundary: complementary hidden carry

Moss `MDPeriodic` combines its nonlinear candidate and direct neighbor-state
carry using an update gate and its complement. Highway Networks formalizes the
same transform/carry topology as `H(x)T(x) + x(1-T(x))`
([arXiv:1505.00387v2](https://arxiv.org/pdf/1505.00387v2)), and Highway LSTM
tests complementary carry gates on hidden-state highways
([arXiv:1709.06436](https://arxiv.org/abs/1709.06436)).

The completed output-gated shortcut was endpoint-neutral but failed its locked
gate: last-10 `-0.649423957824707` versus parent `-0.649488410949707`. It learned
positive gamma `0.00532639` and a `0.00481576` shortcut/main RMS ratio. This
justifies one distinct gate-topology check, not a scalar-dose sweep.

The evidence is transfer-only. TKAN defines `o` as an output gate, whereas Moss
uses an update gate and highway models train a transform gate for that role.
Residual LSTM instead routes both main and shortcut output through `o`
([arXiv:1701.03360v3](https://arxiv.org/pdf/1701.03360v3)); that topology is the
completed failed control. No cited work tests this equation in a Heisenberg NQS.
Failure closes the hidden-carry family.
