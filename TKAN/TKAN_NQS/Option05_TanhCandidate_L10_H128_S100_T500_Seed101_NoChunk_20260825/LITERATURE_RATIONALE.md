# Literature rationale: signed candidate ablation

## Search method

The internal `paper-search-pro` agent path was queried with several formulations
covering LSTM candidate activations, recurrent architecture searches, signed
hidden states, and TKAN. Canonical references were then verified directly by DOI
or exact-title lookup. All five references below resolved in OpenAlex.

## Verified primary references

1. Hochreiter and Schmidhuber, *Long Short-Term Memory* (1997),
   [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).
   Foundational LSTM reference; the standard cell input/candidate is signed and
   bounded rather than logistic-only.
2. Gers, Schmidhuber, and Cummins, *Learning to Forget: Continual Prediction with
   LSTM* (2000),
   [doi:10.1162/089976600300015015](https://doi.org/10.1162/089976600300015015).
   Motivates the forget mechanism for continual streams. The current experiment
   retains TKAN's existing forget gate and its +1 initial bias.
3. Greff et al., *LSTM: A Search Space Odyssey* (2016),
   [doi:10.1109/TNNLS.2016.2582924](https://doi.org/10.1109/TNNLS.2016.2582924).
   A 5,400-run analysis found no tested variant consistently superior to the
   standard LSTM and identified the forget gate and output activation as critical.
4. Jozefowicz, Zaremba, and Sutskever, *An Empirical Exploration of Recurrent
   Network Architectures* (2015),
   [PMLR 37](https://proceedings.mlr.press/v37/jozefowicz15.html).
   More than ten thousand architectures showed recurrent-cell choices are
   task-dependent; it also supports the retained +1 forget-gate bias.
5. Genet and Inzirillo, *TKAN: Temporal Kolmogorov-Arnold Networks* (2024),
   [arXiv:2405.07344](https://arxiv.org/abs/2405.07344).
   Equations 11-16 use sigmoid input, forget, and candidate components. The paper
   also states that its forecasting data are MinMax-scaled to `[0,1]`.

## Transfer to this NQS

The original forecasting TKAN's nonnegative sigmoid candidate is coherent with
its `[0,1]` input setting. In the current complex neural-quantum-state task, the
cell must encode signed correlations and learn an antiferromagnetic phase without
the Marshall rule. Starting from zero, the baseline update keeps its main cell and
hidden states nonnegative. A standard signed candidate is therefore a plausible
task-specific transfer.

This experiment changes exactly one operation:

```text
baseline: candidate = sigmoid(candidate_preactivation)
variant:  candidate = tanh(candidate_preactivation)
```

The input and forget gates remain sigmoid; the +1 forget bias, SineKAN branches,
output gate, heads, snake factorization, Hamiltonian, VMC loss, optimizer, and
sampling protocol remain unchanged. This is an ablation, not a claim that the
TKAN paper's forecasting equation is erroneous.
