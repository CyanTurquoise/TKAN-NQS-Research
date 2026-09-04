# L=8 TensorFlow feasibility record

The original `parityAffect` folder was not modified. All PINN probes used
isolated folders and the same `L=8`, `H=128`, `S=100`, two-coupling scientific
contract.

| Implementation | Sample chunk | Observed outcome |
|---|---:|---|
| TensorFlow original static loops | 2 | More than 6 minutes of graph construction, over 15.5 GiB process/scope memory, no optimizer step; stopped manually. |
| TensorFlow original static loops | 10 | More than 8 minutes, 15.79 GiB scope memory, no optimizer step; stopped manually. |
| TensorFlow original static loops | 20 | More than 5 minutes, monotonic memory growth, no optimizer step; stopped manually. |
| TensorFlow sample/bond `while_loop` refactor | 10 | Seven minutes, about 15.1 GiB RSS and still growing, no optimizer step; stopped manually. |
| TensorFlow eager | 10 | `ResourceExhaustedError`; the allocator reported 45.47 GiB in use and no free block for the coupling-gradient matmul. |
| PyTorch activation-checkpointed | 2 | Two finite steps, 80.47 s and 77.55 s; exit 0. |
| PyTorch activation-checkpointed | 10 | One finite step in 16.69 s; exit 0. |
| PyTorch activation-checkpointed | 20 | One finite step in 8.91 s; exit 0. |
| PyTorch activation-checkpointed | 50 | One finite step in 4.26 s; exit 0. |
| PyTorch activation-checkpointed | 100 | One finite step in 2.16 s; exit 0. |

The PyTorch chunk sweep produced the same energy, variance residual,
coupling-gradient residual, and gradient norm to float32 rounding. The selected
production chunk of 100 is therefore a computational batching choice, not a
change to the sampled estimator.

The framework translation was accepted only after:

1. fixed-state log probability, complex `log(psi)`, `E_loc`, and `dH/dg` rows
   matched the TensorFlow export;
2. the complete fixed-batch loss and all condition-resolved terms matched;
3. all 18 full parameter-gradient tensors matched within float32 tolerance;
4. a full `L=8`, `S=100` optimizer step and checkpoint/evaluation cycle exited
   successfully.

No retry, resume, fallback, exception-handling, or automatic recovery path is
present in the production runner or launcher.
