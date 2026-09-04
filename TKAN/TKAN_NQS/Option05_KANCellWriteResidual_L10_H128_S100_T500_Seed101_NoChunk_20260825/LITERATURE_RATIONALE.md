# Literature rationale: signed KAN cell-write residual

The scalar KAN-to-candidate route improved the bare TKAN endpoint to -0.60642744,
showing that KAN-derived content belongs in persistent memory. It still enters a
sigmoid candidate and therefore remains nonnegative. The earlier experiment that
replaced the entire main candidate with tanh failed, so a wholesale signed
candidate is not supported by these results.

Verified recurrent-KAN work provides a narrower direction. GRU-KAN
([doi:10.32604/ee.2025.075298](https://doi.org/10.32604/ee.2025.075298))
uses KAN in candidate-state computation, while KARN
([doi:10.1016/j.egyr.2024.12.038](https://doi.org/10.1016/j.egyr.2024.12.038))
adds basis and spline content into a recurrent update. Neither defines the
present equation.

This arm retains the validated scalar candidate coupling and adds one bounded
signed write `beta * input_gate * tanh(KAN_logit)` to the main cell. Beta is one
zero-initialized scalar, so the initial function and all original weights are
exactly the scalar winner. It adds one parameter and totals 60,390, 46 above
Moss. This is a literature-motivated NQS hypothesis, not a TKAN correction.
