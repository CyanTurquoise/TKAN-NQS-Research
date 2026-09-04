# SineGRU

> **Current-status note (2026-09-05):** this file originally described the
> architecture before training. Completed experiments now exist under
> `experiments/`; start with the base analysis and the full GPT Pro handoff at
> the repository root. The structural description below remains the model
> contract.

This isolated model keeps the periodic four-direction Moss hidden-state path and
replaces only its two direct linear spin contributions with the five-branch
SineKAN encoder discussed in this task.

## Locked structure

- main hidden width: `H=64`
- branches: `K=5`
- branch input width: `A=4`
- branch output/state width: `D=8`
- sine grid: `G=8`
- local spin dimension: `2`
- trainable parameters, including `Dense(2)` readout: `56,410`
- non-trainable sine phases: `160`

For each lattice site, four causal/pseudo-periodic spin slots are concatenated
to `[B,8]`. Each SineKAN branch combines a learned `[8,4]` spin projection with
its own recurrent `q_i:[B,8] -> [B,4]` projection, then maps `[B,4]` through a
`[B,4,8]` sine bank and a learned `32 -> 8` amplitude layer. The five raw branch
outputs are flattened to `[B,40]`.

The five `q_i` states are carried sequentially in snake order. They are separate
from the four spatial Moss hidden-state slots stored at each lattice site.

Two distinct `[40,64]` maps produce the candidate-spin and update-spin
contributions. They are added to the unchanged Moss hidden contributions before
the original nonlinearities:

```text
candidate = tanh(KAN_candidate_spin + hidden_candidate + candidate_bias)

update = sigmoid(KAN_update_spin + hidden_update + update_bias)

carried = concat(four_hidden_states) Wmerge

hidden = update * candidate + (1-update) * carried
```

The branch path does not receive the four main hidden states. The four main
hidden states remain confined to the candidate-hidden, update-hidden, and
`Wmerge` paths.

`PeriodicSineGRU.call(spins)` accepts a binary configuration shaped
`[B,L^2]` in the existing `x*L+y` flat order and returns per-site logits shaped
`[B,L^2,2]`.

`model.py` retains the original `PeriodicSineGRU` backbone. The separate
`nqs.py` wrapper adds the Moss-style autoregressive NQS interface without
replacing that class:

```text
PeriodicSineGRUNQS(
    lattice_size,
    use_complex,
    h_symmetries,
    seed,
    kernel_initializer,
    tf_dtype,
)

sample(num_samples) -> configurations [B,L^2]

log_probsamps(configurations, symmetrize, parity)
    -> log probability [B]
    -> complex log amplitude [B]
```

With `use_complex=True`, a separate Moss-style `Dense(64 -> 2)` phase head
produces a conditional phase through `pi * softsign`; selected conditional
phases are summed over the lattice. This adds `130` trainable parameters, for
`56,540` total. With `use_complex=False`, the imaginary log amplitude is zero.

`h_symmetries=True` activates Moss's fixed-magnetization/U(1) sampling mask.
`symmetrize=True` activates the square C4v orbit, and `parity=True` additionally
includes global spin inversion. The targeted complex-interface tests set all
three options to false except `use_complex=True`.

At every site the model computes the conditional logits before inserting the
sampled or supplied current spin into the spatial context. The sampler therefore
uses ancestral sampling and the scorer preserves the same causal prefix
boundary. The product of the normalized site conditionals defines a normalized
wavefunction probability.

The folder contains no Hamiltonian or VMC loop. Marshall-sign handling remains
outside the wavefunction, as in Moss, and is not applied here. The wrapper adds
no fallback, clipping, automatic repair, or extra validation.

This directory defines a new, untrained NQS architecture. It does not inherit
the results of any previous Option-5 or Moss experiment.
