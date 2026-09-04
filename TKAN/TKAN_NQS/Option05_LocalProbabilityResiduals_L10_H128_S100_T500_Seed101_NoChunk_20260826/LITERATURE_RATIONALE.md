# Causal local probability residuals

The final checkpoint diagnostic shows that the best TKAN already has more accurate
flip phases than Moss, while small residual differences remain in nearest-neighbor
spin statistics and connected-state magnitude. 2D recurrent NQS architectures
feed causal horizontal and vertical spins into their conditionals. This arm adds
three zero-initialized `2 -> 2` logit residuals for the horizontal, upper, and
periodic-wrap spins. It is an exact normalized causal/Jastrow-like amplitude
factor, adds 12 parameters, and leaves phase and recurrence unchanged.
