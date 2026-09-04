# Execution notes

## Run identity

- Hamiltonian: periodic square spin-1/2 J1-J2, `J1=1`, `J2=0.5`.
- Lattice/model/training: L10, H70, S100, 500 Adam updates, learning rate
  `5e-4`, seed 101, complex wavefunction.
- Local-energy workload: 200 J1 bonds plus 200 J2 bonds in one full,
  unchunked `100 x 400` call per update.
- Arms: fresh original Moss and three independent, near-parameter-matched
  shared-WavKAN replacements of `W`, `Wg`, or `Wmerge`.

The model sources are byte-identical to the preceding shared-WavKAN experiment.
Only the experiment-side VMC local-energy function and its protocol metadata
were changed from nearest-neighbour Heisenberg to J1-J2. The raw directory still
contains the legacy label `AFHeisenberg` because the unchanged Moss dispatcher
accepts that label; `protocol.json`, the experiment source hashes, and
`j1j2_energy.py` identify the Hamiltonian actually evaluated.

## Interruption and exact resume

The enclosing app/session interrupted the original sequential launcher after
the update-gate arm had saved step 300. This was an external process
interruption, not a non-finite model state or a training failure. The arm was
resumed with `resume_experiment.py` from checkpoint `ckpt-3`; the checkpoint
restored the model variables, Adam optimizer state, global step, temperature,
and the first 300 logger rows. Execution continued at step 301 and produced a
continuous 500-row artifact. The final `result.json` records
`resumed_from_checkpoint: true` and the resume environment.

The resume created a second graph trace at step 301 (`33.1919 s`, versus about
`6.856 s` for neighbouring steps). This inflates the update arm's recorded
total time but does not invalidate its energy sequence. The carry arm was then
launched fresh, rather than resumed or reused.

## GPU timing qualification

An unrelated process began using physical GPU 1 during the later carry-arm
steps. The carry median was `6.6934 s` over steps 1--300 and `7.3617 s` over
steps 301--500; GPU memory at the final snapshot was 21,986 MiB rather than the
approximately 17,344 MiB seen for an uncontended shared-WavKAN process. Its
energy data remain finite and complete, but its late timing and total runtime
are externally contaminated.

For timing interpretation, use the clean post-trace medians for original Moss
(`0.08585 s`), candidate `W` (`6.86230 s`), and update `Wg` (`6.85670 s`), plus
the carry arm's early-window median (`6.69342 s`). Do not use the raw carry
total, or the resumed update total, to rank implementation speed.

## Completion and evidence boundary

- All four final checkpoints exist.
- All four `training.csv` files contain 500 finite rows, for 2,000 rows total.
- No chunking, retry, fallback, repair, automatic batch reduction, or hidden
  CPU fallback was used.
- One seed was run and no independent post-checkpoint evaluation was added.
- Training rows are correlated optimizer states; they are not independent
  replicates and do not support p-values or between-seed confidence intervals.
