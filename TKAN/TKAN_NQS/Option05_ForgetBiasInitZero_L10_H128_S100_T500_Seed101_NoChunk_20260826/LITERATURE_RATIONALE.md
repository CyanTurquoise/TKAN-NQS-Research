# Literature rationale: zero forget-bias dose response

Primary recurrent-network literature favors a positive forget-gate bias. Gers,
Schmidhuber, and Cummins advocated positive initialization
([doi:10.1162/089976600300015015](https://doi.org/10.1162/089976600300015015)),
and Jozefowicz, Zaremba, and Sutskever found that bias one improved the LSTM in
their large architecture study
([PMLR 37](https://proceedings.mlr.press/v37/jozefowicz15.html)). Chrono
initialization likewise assigns biases from expected dependency timescales
([arXiv:1804.11188](https://arxiv.org/abs/1804.11188)).

No scoped primary recurrent-NQS/VMC paper comparing forget-bias initializers was
located. Hibat-Allah et al. use GRUs and optimize their gate biases without such
an initialization ablation
([doi:10.1103/PhysRevResearch.2.023358](https://doi.org/10.1103/PhysRevResearch.2.023358)).
The official TKAN code defaults to a forget bias of one.

Zero is therefore not literature-preferred. This stronger dose is justified only
conditionally: the locked 0.5 arm improved the unchanged 0.12 parent from
`-0.649075668334961` to `-0.649488410949707` on last-10 energy per site while
retaining 60,475 parameters. The zero arm tests whether that observed direction
continues. It is an aggressive TKAN-NQS dose-response hypothesis, not an upstream
correction or a published NQS prescription.
