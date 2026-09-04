# Figure catalog

All figures are exported as editable SVG, PDF, 600-DPI PNG, and 600-DPI TIFF.

1. `figure-01-wavgru-energy-vs-step`: all WavGRU rows, trailing-10 mean,
   within-step SEM, and the classical Neel E/N=-0.5 reference.
2. `figure-02-wavgru-energy-vs-time`: the same trajectory against cumulative
   recorded training time including the first traced step.
3. `figure-03-parent-vs-wavgru-energy`: matched SineGRU/WavGRU trailing means by
   optimizer step and cumulative time; last-10 delta=-0.0001021004/site.
4. `figure-04-training-time-comparison`: per-step time on a log scale and total
   recorded training time for both runs.

The curves are one-seed correlated training diagnostics. The final checkpoint
is one update newer than the final energy row and was not independently
evaluated.
