# Option-5 H118 versus parityAffect RNN H64

This isolated experiment compares two nearly parameter-matched complex
autoregressive neural quantum states under one identical full-batch protocol:

- option 5 with H118: 49,908 parameters;
- parityAffect baseline RNN with H64: 50,564 parameters.

Both use periodic square Heisenberg L10, 100 samples/update, 200 updates, Adam
`5e-4`, seed 101, and no Marshall, U(1), C4v, or final evaluation. Local energy
evaluates all 100 samples and 200 bonds together. The option-5 arm runs first;
the RNN arm starts only after its complete result and checkpoint are written.

No source model or former result is modified. There is no retry, resume,
fallback, adaptive batching, or automatic memory response.

Run:

```sh
sh scripts/run_serial.sh
```
