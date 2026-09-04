# Statistical appendix

## Comparison contract

- Primary metric: arithmetic mean of energy/site over CSV rows 491-500; lower is better.
- Unit: one complete training run (seed 101), not individual update rows.
- Run count: n=1 per arm.
- Requested protocol: L=10 periodic square Heisenberg, 100 samples/call, 500 calls, initial LR 5e-4, full 20,000 connected configurations, no Marshall sign.

## Valid descriptive contrasts

| Contrast | Last-10 delta E/site | Interpretation |
|---|---:|---|
| SineKAN parent - Moss | +0.07887217 | Original bare gap |
| Best TKAN - SineKAN parent | -0.07457914 | Descriptive improvement |
| Best TKAN - Moss | +0.00429303 | Residual stage-1 gap |

## Inferential blocker

No Shapiro-Wilk test, t-test, Wilcoxon test, confidence interval, standardized effect size, or multiple-comparison-adjusted p-value is valid with one architecture-level run per arm. The 500 update rows cannot substitute for independent seeds because they are temporally dependent and share evolving parameters and samples. The many exploratory ablations also create winner-selection bias.

## Runtime boundary

Moss used TensorFlow 2.17.1 and TKAN used TensorFlow 2.21/Keras 3.14; recorded seconds are execution evidence, not a hardware-independent architecture benchmark. Local-energy computation is otherwise the same full 100x200 path.
