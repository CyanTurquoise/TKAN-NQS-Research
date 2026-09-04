# Paper evidence boundary

Source: Andrew Jreissaty et al., *Entanglement and optimization within
autoregressive neural quantum states*, Physical Review Research 8, 013147
(2026), DOI `10.1103/t2cg-kr7y`.

The paper defines softmax in Eq. (9) and the square-modulus normalization in
Eq. (10):

\[
\operatorname{MOD}(r_j)=\frac{r_j^2}{\sum_i r_i^2}.
\]

Its demonstrated result is primarily an ensemble result: final-layer softmax
can exponentially suppress entanglement and fluctuations in randomly
initialized autoregressive RNN and transformer wavefunctions, whereas MOD
retains autoregressive normalization and removes that large-scale exponential
suppression.

The paper does **not** establish that MOD universally lowers VMC energy. Its
conclusion describes preliminary Heisenberg and modified Haldane-Shastry
ground-state simulations using stochastic reconfiguration, restricted to
specific Gaussian-initialization regimes, and explicitly says that further
testing is required and success is likely model-dependent.

The present experiment is therefore a model-specific transfer test, not a
paper reproduction: it uses the three local 2D complex NQS models, their frozen
Glorot-derived initializations, Adam at `5e-4`, 100 samples per update, and 500
updates. No paper instruction or external code is executed.
