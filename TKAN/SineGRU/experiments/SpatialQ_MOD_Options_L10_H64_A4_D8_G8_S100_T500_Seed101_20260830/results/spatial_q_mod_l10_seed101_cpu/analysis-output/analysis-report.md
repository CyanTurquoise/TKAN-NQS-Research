# Spatial-q square-modulus comparison

## Analysis question

Under the same one-seed L10/H64/K5/A4/D8/G8, 100-sample, 500-step,
Adam 5e-4, complex/no-symmetry protocol, does replacing the global snake q path
with spatial q routing improve the square-modulus control? The three spatial-q
arms use the same CPU execution. The unchanged control is a prior GPU run and is
an energy reference only; its runtime is not compared with the CPU arms.

| Model | Params | Final E/N | Best E/N | Last-10 E/N | Last-50 E/N | Diagnostic E/N | Ratio | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global snake q (prior GPU reference) | 56,540 | -0.572358360 | -0.584773712 | -0.574994102 | -0.567359839 | -0.575415432 | 0.2044 | 162.974 |
| Spatial q: four-slot average | 56,540 | -0.566158905 | -0.576095276 | -0.565535362 | -0.555566569 | -0.571586788 | 0.1615 | 308.971 |
| Spatial q: horizontal + upper | 56,740 | -0.517592468 | -0.521461143 | -0.516372768 | -0.507245936 | -0.521230459 | 0.0831 | 328.475 |
| Spatial q: four separate directions | 57,140 | -0.463527641 | -0.515496864 | -0.459310623 | -0.459199494 | -0.450565308 | 0.0286 | 392.839 |

## Descriptive decisions

The primary decision metric is the sustained last-10 ordinary sampled energy,
supported by last-50 and matched checkpoint diagnostics. Isolated minima are not
treated as wins. Exact deltas versus the unchanged global-q control are recorded
in `comparison.json`.

## Claim boundary

- Allowed: describe which spatial-q arm had a lower one-seed finite-budget tail
  energy and how its connected-state diagnostics changed.
- Forbidden: statistical superiority or a general claim that 2D q routing is
  better, because there is one seed per arm and exploratory variant selection.
