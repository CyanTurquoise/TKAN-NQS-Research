# Local document audit and implementation contract

The workspace contains three papers. They serve different roles and should not
be blended into one claimed implementation.

| Local document | What it establishes | Current-step use |
|---|---|---|
| `TKAN/2405.07344v4.pdf` | Original TKAN/RKAN recurrence and LSTM-style gating | Implemented unchanged here |
| `TKAN/2502.17144v3.pdf` | Normalized autoregressive RNN neural quantum state | Contract for a later `TKAN_NQS` conversion |
| `KAN_NQS/2506.01891v4.pdf` | Whole-configuration SineKAN wavefunction sampled by Metropolis | Related KAN-NQS evidence, not an autoregressive template |

## Original TKAN contract

For branch `l` at time `t`, paper Eqs. (8)-(10) define

```text
s[l,t]       = W_x[l] x[t] + W_h[l] substate[l,t-1]
kan_out[l,t] = KAN[l](s[l,t])
substate[l,t]= w_old[l] substate[l,t-1] + w_new[l] kan_out[l,t]
```

The current KAN outputs, not the updated substates, are concatenated. Paper
Eqs. (13)-(16) use that concatenation for the output gate:

```text
r[t] = concat(kan_out[1,t], ..., kan_out[L,t])
o[t] = sigmoid(W_o r[t] + b_o)
c[t] = f[t] * c[t-1] + i[t] * candidate[t]
h[t] = o[t] * tanh(c[t])
```

The full recurrent state is `(h, c, substate[1], ..., substate[L])`. The
released model resolves the paper's unspecified RKAN update matrices as two
learned elementwise weight vectors per branch.

Paper ambiguities resolved from the authors' source:

- Eq. (8) uses the current `x[t]`, despite Figure 3 showing `x[t-1]`.
- The output gate consumes current branch KAN outputs.
- The TensorFlow implementation uses a sigmoid cell candidate, matching the
  v4 equation; Figure 3 instead depicts `tanh`.
- Every KAN branch forces layer normalization in the authors' source.

## Later autoregressive NQS contract

The RNN-NQS paper factorizes a normalized spin probability as

```text
p(sigma) = product_i p(sigma_i | sigma_<i),
Re log Psi(sigma) = 0.5 * sum_i log p(sigma_i | sigma_<i).
```

A later TKAN-NQS implementation therefore must:

1. consume only the already generated spin prefix;
2. attach a two-state categorical amplitude head to the TKAN recurrent core;
3. use identical site order for ancestral sampling and configuration scoring;
4. keep phase output separate so it cannot change sampling probabilities;
5. renormalize conditionals after any fixed-magnetization mask; and
6. prove normalization and causality by exact enumeration on small systems.

The SineKAN-NQS paper does not supply that contract: its network reads the
entire configuration, emits one real scalar, and uses Metropolis-Hastings.
It is relevant evidence that KAN components can parameterize wavefunctions,
but copying it would not produce an autoregressive NQS.

## Current boundary

This first step stops at a tested, original time-series TKAN. It does not claim
that the model is already normalized as a wavefunction or usable for VMC.
