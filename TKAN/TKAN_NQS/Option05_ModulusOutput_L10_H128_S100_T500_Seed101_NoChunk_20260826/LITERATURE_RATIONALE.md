# Literature rationale: square-modulus conditional normalization

Jreissaty et al., *Entanglement and optimization within autoregressive neural
quantum states* ([arXiv:2509.12365](https://arxiv.org/abs/2509.12365)), define
the normalized alternative `MOD(r_j)=r_j^2/sum_i r_i^2` and show that softmax can
suppress entanglement and fluctuations in random autoregressive RNN ensembles.
They explicitly state that VMC success requires model-specific testing.

This is directly relevant to the checkpoint diagnosis: the best TKAN has accurate
flip phases but smaller connected-state amplitude ratios than Moss. This arm
changes only the Dense(2) conditional normalization from softmax to MOD. Sampling
and scoring use the same log probabilities, exact autoregressive normalization is
retained, and no epsilon, clipping, fallback, or new parameter is added.

The scholarly metadata verifier had not indexed this very recent preprint, but the
official arXiv v3 HTML was available and inspected. The transfer remains an
experimental hypothesis, not a paper-claimed VMC improvement.
