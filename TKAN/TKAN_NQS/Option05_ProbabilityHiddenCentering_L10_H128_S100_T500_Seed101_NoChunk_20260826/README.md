# Option-5 probability-hidden centering fallback

This copy-on-write arm starts from the current `0.12` probability-head,
`+0.5` forget-bias winner. It adds one trainable scalar `gamma`, initialized to
zero, and changes only the hidden vector supplied to the probability head:

```text
h_probability = h - gamma * mean(h, feature_axis)
```

The phase head, recurrence, spatial frontiers, SineKAN branches, optimizer,
Hamiltonian, and full-batch no-chunk VMC path are unchanged. At `gamma=0`, all
weights, samples, log probabilities, and complex amplitudes are exactly the
parent. The new parameter count is 60,476.

This is a low-priority amplitude-readout optimization probe, not LayerNorm and
not a signed-hidden recurrence. The locked production protocol remains L=10,
H=128, seed 101, 100 samples per call, 500 Adam calls, constant learning rate
`5e-4`, learned complex phase, and no Marshall, U(1), C4v, spin-parity, global
spin-flip, or chunk mechanism.

Only CPU-focused tests are run during package creation. The 500-step GPU run is
not launched.
