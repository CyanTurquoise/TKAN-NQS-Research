# Literature rationale: forget-bias 0.7 dose completion

Primary recurrent-network studies favor a positive forget-gate bias. Gers,
Schmidhuber, and Cummins advocated positive initialization
([doi:10.1162/089976600300015015](https://doi.org/10.1162/089976600300015015)),
and Jozefowicz, Zaremba, and Sutskever found that bias one improved the LSTM
([PMLR 37](https://proceedings.mlr.press/v37/jozefowicz15.html)). No scoped
primary recurrent-NQS/VMC paper comparing forget-bias values was located.

The completed bias-1, bias-0.5, and bias-0 trajectories are locked. Their
last-10 energies per site are `-0.649075668334961`, `-0.649488410949707`, and
`-0.6463182754516602`. A quadratic through those three points has a last-10
vertex at `0.6924006899268962`; the corresponding last-20 vertex is
`0.6400817383341941`. The selected value 0.7 is the rounded primary-metric
vertex and preserves the positive direction favored by general LSTM evidence.

This interpolation is low-confidence. The half-versus-one improvement is only
`0.000412742614746`, smaller than the observed last-10 row fluctuations. The
fit predicts only `-0.6497536730962801`, still above bare Moss. This is one
final dose-completion run, not a statistically established optimum, upstream
TKAN correction, or published NQS prescription.
