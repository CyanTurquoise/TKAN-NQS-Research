# Moss-interface normal-GRU/reset sequence

This isolated experiment preserves the periodic Moss four-spin/four-hidden
wavefunction interface, sampler, scorer, probability/phase heads, Hamiltonian,
and VMC workflow while comparing four recurrent cells.

| Arm | Cell | H | Trainables |
| --- | --- | ---: | ---: |
| `original_moss_h70` | original `MDPeriodic` | 70 | 60,344 |
| `normal_gru_h70` | merge-first standard GRU | 70 | 36,474 |
| `normal_gru_h91` | near-budget merge-first GRU | 91 | 60,792 |
| `sine_reset_gru_h91` | H91 GRU + zero-started five-branch SineKAN reset correction | 91 | 66,072 |

The standard cells preserve the call signature

```text
inputs = four [B,2] directional spin tensors
states = four [B,H] directional hidden tensors
output, new_state = [B,H], [B,H]
```

They first merge the four hidden states and then apply conventional update,
reset, and candidate equations. The final arm adds five stateless spin-only
SineKAN branches to the reset preactivation through a zero-initialized `[40,H]`
projection. There is no q state.

The H91 GRU and reset-correction arm have identical shared weights, heads,
logits, and `log_psi` at initialization. The correction projection alone starts
at zero; no inactive parameter padding is used.

All runs use periodic L10, 100 samples/update, 500 Adam steps, learning rate
5e-4, seed 101, complex phase, original probability floor and gradient clipping,
and no Marshall/U(1)/C4v/parity constraints.

```sh
TF_USE_LEGACY_KERAS=1 CUDA_VISIBLE_DEVICES=1 MPLCONFIGDIR=/tmp/moss-gru-reset \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -u -B run_all.py \
  --output-root results/moss_normal_gru_reset_sequence_l10_seed101_gpu1_20260902
```

The merge-first GRU is a recurrent reparameterization, not a pure reset-gate
addition: it compresses four directional hidden states before all gates. H91 is
only near parameter matched to Moss H70. The Sine-reset arm adds 5,280
trainables and is not budget matched.

## Completed seed-101 result

| Arm | Last-10 E/N | Recorded step time |
| --- | ---: | ---: |
| Original Moss H70 | -0.6528587494 | 43.289 s |
| Normal GRU H70 | -0.4937936401 | 49.685 s |
| Normal GRU H91 | -0.4953573341 | 53.418 s |
| Sine-reset GRU H91 | -0.4952920570 | 138.044 s |

Only the original Moss arm escaped substantially below the classical Neel
reference E/N=-0.5. The trained Sine-reset projection norm was 1.233082, so its
null improvement is not explained by the correction remaining exactly inactive.
This is a descriptive one-seed, finite-budget result, not an inferential claim.

```sh
MPLCONFIGDIR=/tmp/moss-gru-reset-analysis \
/path/to/TKAN/TKAN/Env/MossTF217/bin/python -B analyze_results.py \
  --run-root results/moss_normal_gru_reset_sequence_l10_seed101_gpu1_20260902
```

The validated report and plots are under the run root's `analysis/` directory.
