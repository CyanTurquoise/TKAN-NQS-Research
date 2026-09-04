# Literature rationale: per-channel candidate-route strength

The verified TKAN, GRU-KAN, and KARN literature motivates testing nonlinear KAN
features in recurrent content, but none specifies this exact Option-5 equation.
The immediately preceding scalar arm supplied the causal evidence needed for this
refinement: one zero-initialized global KAN-to-candidate strength improved the
last-10 energy from -0.59422400 to -0.60642744 and learned alpha=0.07786795.

This arm changes only that scalar into an H128 vector. Every component begins at
zero, so it has the same initial wavefunction as both the scalar arm and its
context-aware-branch parent. The candidate equation, branch context, traversal,
heads, Hamiltonian, and optimizer are unchanged. The vector asks whether distinct
memory channels need different signs or strengths rather than forcing a single
global attenuation.

It adds 127 parameters relative to the scalar winner and totals 60,516, only 172
above Moss. This is a result-driven capacity refinement, not a published
architecture and not a correction to original TKAN.
