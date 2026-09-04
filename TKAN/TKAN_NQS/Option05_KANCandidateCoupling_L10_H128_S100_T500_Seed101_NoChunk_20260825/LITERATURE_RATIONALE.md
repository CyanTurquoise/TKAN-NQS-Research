# Literature rationale: KAN aggregate in the candidate path

The verified TKAN paper ([arXiv:2405.07344](https://arxiv.org/abs/2405.07344))
uses its concatenated RKAN outputs only to form the output gate (Eqs. 13-14); its
candidate is an ordinary sigmoid affine transformation (Eq. 15). The live Option
5 is faithful to those equations. Standard LSTM-style cells distinguish the
candidate content from the output gate, so sending the same nonlinear signal to
both is not a paper-prescribed correction.

The preceding NQS-only intervention nevertheless gave the five SineKAN branches
direct access to mixed chain-plus-upper hidden context and improved the last-10
energy from -0.58313025 to -0.59422400. That shows the learned KAN aggregate is
useful for this lattice task, while it still directly controls only one gate.

This follow-up adds a single scalar `alpha`, initialized to zero, and changes only
the main candidate to `sigmoid(z_candidate + alpha * z_KAN)`. The KAN output gate,
all branch equations, and every other path remain unchanged. Zero initialization
preserves the complete previous-winner wavefunction and allows the data to learn
the sign and strength of the coupling. The model has 60,389 parameters, 45 above
Moss.

No cited study tests this coupling. It is a one-parameter NQS transfer hypothesis,
not a faithful TKAN variant and not evidence that the original architecture is
wrong for time-series forecasting.
