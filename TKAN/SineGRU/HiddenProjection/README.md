# HiddenProjection SineGRU

This isolated variant leaves `SineGRU/model.py` and `SineGRU/nqs.py`
unchanged. It adds the four spatial Moss hidden states to every SineKAN branch
through a learned projection while retaining the existing branch input width.

## Isolated architectural change

The parent branch input is

```text
a_k = spin_context [B,8] W_spin,k [8,4]
    + q_k [B,8] W_state,k [8,4]
```

This variant uses

```text
hidden_context = concat(h_1, h_2, h_3, h_4) : [B,256]

a_k = spin_context W_spin,k
    + q_k W_state,k
    + hidden_context W_hidden,k

W_hidden,k : [256,4]
```

Each of the five branches has an independent Glorot-initialized hidden
projection. This adds `256*4 = 1,024` trainable parameters per branch and
`5,120` in total. The SineKAN dimensions remain `A=4`, `D=8`, and `G=8`; no
raw 256-dimensional concatenation enters the sine bank.

The real-backbone trainable count is `61,530`, compared with `56,410` for the
parent. The complex NQS phase head adds the unchanged 130 parameters, giving
`61,660` for the experiment model. The fixed phase tensors remain 160
non-trainable scalars.

The four hidden inputs are causal or still-zero neighbour slots produced by the
unchanged periodic snake scan. Candidate-hidden, update-hidden, merge, branch
state, probability, and phase paths are retained. No clipping, fallback,
normalization change, or automatic repair is introduced.
