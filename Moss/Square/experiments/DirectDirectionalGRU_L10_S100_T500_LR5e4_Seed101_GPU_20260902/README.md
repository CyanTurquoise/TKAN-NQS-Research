# Direct-directional GRU tests

This isolated experiment tests whether restoring Moss's direct access to all
four directional hidden states alleviates the failure of the merge-first GRU.
It runs two variants:

| Arm | H | Trainables | Comparison |
| --- | ---: | ---: | --- |
| `direct_gru_h70` | 70 | 80,574 | same hidden width as Moss H70 |
| `direct_gru_h60` | 60 | 59,464 | near Moss H70's 60,344-parameter budget |

At each site, `X` concatenates four `[B,2]` spin inputs and `S` concatenates
four `[B,H]` directional states. Update and reset use direct `[X,S]`
projections. The same H-dimensional reset is applied separately to each of the
four states before their direct candidate projection. `Wmerge` is used only for
the carried-content path:

```text
z = sigmoid([X,S] Wupdate + bupdate)
r = sigmoid([X,S] Wreset + breset)
Sr = concat(r*h1, r*h2, r*h3, r*h4)
candidate = tanh([X,Sr] Wcandidate + bcandidate)
carry = S Wmerge
h = z*candidate + (1-z)*carry
```

The periodic scan, probability and phase heads, sampler, scorer, Hamiltonian,
VMC estimator, Adam optimizer, probability floor, and gradient clipping are
unchanged. Both arms use periodic L10, 100 samples/update, 500 steps, learning
rate 5e-4, seed 101, complex phase, and no Marshall/U(1)/C4v/parity constraints.

The already completed fresh Moss H70 seed-101 run from the immediately
preceding matched experiment is used as a source-verified comparator; it is not
silently rerun or treated as an independent replicate.

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 \
MPLCONFIGDIR=/tmp/direct-directional-gru \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/direct_directional_gru_l10_seed101_gpu1_20260902
```
