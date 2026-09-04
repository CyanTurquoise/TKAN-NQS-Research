# Literature rationale: negative sigmoid-candidate bias

The half-forget-bias winner retains TKAN's sigmoid main candidate. With zero
candidate bias and zero initial state, its first-site input gate and candidate
are both 0.5, so the first cell state is 0.25. A read-only trace over 100
self-sampled configurations finds an initial cell mean of 0.670447 and maximum
of 1.752211; cell and hidden values are all positive. At the completed
checkpoint, the candidate-bias block remains close to zero (mean 0.003699,
range -0.014397 to 0.035912), while the cell mean and maximum are 0.923049 and
4.264760. This establishes positive-state drift, but it does not establish that
the drift causes the remaining energy error.

Setting only the candidate bias to -0.5 changes the zero-context candidate from
0.5 to `sigmoid(-0.5)=0.3775407` and the first cell state to 0.1887703. Its
sigmoid derivative is 0.2350, only about 6% below the maximum derivative at
zero. In the same read-only trace, the initial cell mean falls to 0.501381 and
the maximum to 1.175469. The state remains strictly positive: this arm reduces
the initial drift and does not reproduce Moss's signed state.

Six primary references were verified. Genet and Inzirillo's TKAN
([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)) deliberately uses a
sigmoid candidate, consistent with its MinMax-scaled `[0,1]` forecasting data.
Foundational LSTM work
([doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735))
and recurrent-NQS work
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358))
use signed recurrent transformations. Glorot and Bengio's 2010 analysis shows
that the nonzero mean of logistic sigmoid activations can slow learning and
promote saturation in deep networks. Recurrent Batch Normalization
([arXiv:1603.09025](https://arxiv.org/abs/1603.09025)) explicitly centers
recurrent preactivations, but batch-dependent normalization is outside this
autoregressive-NQS contract. Jreissaty et al.
([doi:10.1103/t2cg-kr7y](https://doi.org/10.1103/t2cg-kr7y)) reinforce that
autoregressive-NQS initialization and activation choices are model dependent.

No primary paper located in the focused search prescribes a negative sigmoid
candidate bias for TKAN or NQS. The value -0.5 is therefore a conservative,
diagnostic-driven one-factor probe. The previously tested tanh candidate changed
the activation, sign range, and derivative and performed worse; it does not
answer this milder initialization question.
