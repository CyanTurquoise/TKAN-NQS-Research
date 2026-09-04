# Literature rationale: upper-spin probability residual

The 2D recurrent NQS papers by Hibat-Allah et al. and Moss et al. feed causal
neighbor spins into the representation that determines conditional probabilities.
The current winner's distinct upper-spin KAN-branch map substantially improved
energy, validating that directional spin signal.

A matched 100-sample checkpoint diagnostic shows that the winner's mean flip-phase
error is already lower than Moss's, but its mean opposite-bond wavefunction-ratio
magnitude remains 0.7058 versus 0.7882. Its missing energy is therefore dominated
by amplitude/quantum-fluctuation weight rather than average phase sign.

This arm adds only a zero-initialized `2 -> 2` upper-spin residual to probability
logits, used identically in sampling and scoring. The recurrent cell and phase are
unchanged; the initial wavefunction is exact. Four parameters yield 60,434 total,
90 above Moss. This direct readout residual is a diagnostic NQS approximation,
not an equation used by the cited recurrent models.
