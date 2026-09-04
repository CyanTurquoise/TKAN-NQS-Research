# Moss-carry TKAN sequence

This isolated model retains the periodic Moss four-spin/four-hidden interface,
copies a fresh untrained Moss H64 candidate, update, `Wmerge`, and both heads,
and adds two zero-start mechanisms:

```text
candidate_M = tanh([X,S] W + b)
update_M_logit = [X,S] Wg + bg
carry_M = S Wmerge

[i,f,g] = split(sigmoid(X Kx + S Kh + b_tkan))
c' = i * g + f * c
v = candidate_M + lambda * (tanh(c') - candidate_M)
o = sigmoid(update_M_logit + gamma * KAN_output)
h = o * v + (1-o) * carry_M
```

`X:[B,8]` concatenates four spin slots. `S:[B,256]` concatenates four
spatial hidden slots. One cell state and five branch states are carried globally
in snake order; adding four directional cell states would be a different
multidimensional-LSTM design.

All four arms allocate the same 105,950 trainable parameters and start from the
same wavefunction:

| Arm | Effective lambda | Effective gamma |
|---|---:|---:|
| `exact_moss` | fixed zero mask | fixed zero mask |
| `tkan_memory_only` | trainable, starts zero | fixed zero mask |
| `kan_output_only` | fixed zero mask | trainable, starts zero |
| `full_hybrid` | trainable, starts zero | trainable, starts zero |

The anchor is exact for the Moss recurrence and un-clipped mathematical
wavefunction under the shared Keras-3 harness. It is not the historical Moss
training protocol, which used probability and gradient clipping.
