# Figure catalog

1. `figure-01-energy-per-site-vs-step`: every unfiltered row, within-step SEM,
   and trailing-10 means versus optimizer step.
2. `figure-02-energy-per-site-vs-time`: the same trajectories versus cumulative
   recorded time, including first-step tracing.
3. `figure-03-energy-full-and-tail`: full and steps 350--500 trailing-10 views.
4. `figure-04-training-time`: all per-step times plus total recorded-time bars.
   The update bar is hatched because step 301 retraced after an exact
   checkpoint resume; the carry bar is separately hatched because an unrelated
   GPU workload overlapped its later steps. Raw totals for those bars are not a
   clean speed ranking.
5. `figure-05-parameter-budget-and-outcome`: trainable counts and last-10 means.

Every figure includes original Moss and all three independent shared-WavKAN arms, uses
all relevant rows, and is exported as editable SVG/PDF plus 600-dpi PNG/TIFF.
The horizontal `E/N=-0.25` line is the classical product-state reference at
`J2/J1=0.5`, not the quantum ground-state energy.
