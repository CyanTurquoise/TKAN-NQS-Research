# ResidualAdded

This isolated model preserves the parent periodic SineGRU and adds two direct
affine spin residual routes. The parent files under `SineGRU/` are unchanged.

```text
spin_context = concat(four spin inputs)                 [B,8]

candidate_affine_spin = spin_context W_candidate_res   [B,64]
update_affine_spin    = spin_context W_update_res       [B,64]

candidate = tanh(
    KAN_candidate_spin
    + candidate_affine_spin
    + hidden_candidate
    + existing_candidate_bias
)

update = sigmoid(
    KAN_update_spin
    + update_affine_spin
    + hidden_update
    + existing_update_bias
)
```

Both new kernels have shape `[8,64]`, contributing `2 x 8 x 64 = 1,024`
trainable parameters. They are initialized to zero, so the model exactly
reproduces the parent at initialization while allowing the optimizer to learn
the direct spin corrections.

| Boundary | Parent | ResidualAdded |
| --- | ---: | ---: |
| Probability-only model | 56,410 | 57,434 |
| Complex NQS | 56,540 | 57,564 |
| Non-trainable sine phases | 160 | 160 |

The NQS interface remains:

```text
sample(num_samples)
log_probsamps(samples, symmetrize, parity)
```

No clipping, fallback, automatic repair, Hamiltonian, or VMC loop is contained
in the model folder. The matched experiment is stored under `experiments/`.
