# Literature rationale: half-strength forget-bias initialization

Six intended references were existence-verified against OpenAlex, Crossref, and
Semantic Scholar before this arm was specified.

## Primary evidence

- Gers, Schmidhuber, and Cummins introduced the adaptive LSTM forget gate and
  advocated positive initial forget biases
  ([doi:10.1162/089976600300015015](https://doi.org/10.1162/089976600300015015)).
- Jozefowicz, Zaremba, and Sutskever evaluated more than ten thousand recurrent
  architectures and found that a forget-gate bias of one substantially improved
  their LSTM
  ([PMLR 37](https://proceedings.mlr.press/v37/jozefowicz15.html)).
- Tallec and Ollivier derived chrono initialization, in which gate biases encode
  expected dependency timescales, and reported improvements on long-memory tasks
  ([arXiv:1804.11188](https://arxiv.org/abs/1804.11188)).
- Gu et al. showed that gates operating near one can become difficult to learn
  because sigmoid saturation reduces gate gradients
  ([PMLR 119](https://proceedings.mlr.press/v119/gu20a.html)).

## NQS and TKAN boundary

Hibat-Allah et al. use GRUs for their gated recurrent neural quantum states and
optimize their gate biases, but do not compare bias initializers
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).
The TKAN paper defines a forget bias in its LSTM-inspired cell but does not
prescribe its value ([arXiv:2405.07344](https://arxiv.org/abs/2405.07344)). The
official TKAN code defaults to `unit_forget_bias=True`, explicitly following the
general Jozefowicz recommendation.

No scoped primary recurrent-NQS/VMC study comparing forget-gate bias
initialization was located. The literature therefore favors retaining a positive
bias and does not predict that lowering it will improve this model. Bias 0.5 is
selected as a conservative, predeclared interpolation: it halves the upstream
positive logit offset while preserving its sign. Bias zero would be a more
aggressive and less literature-supported intervention.

This arm changes initialization only. It is a TKAN-NQS optimization hypothesis,
not a faithful upstream TKAN correction and not a reproduction of a published
NQS experiment.
