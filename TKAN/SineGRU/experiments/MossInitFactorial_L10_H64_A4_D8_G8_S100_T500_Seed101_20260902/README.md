# SineGRU Moss-compatible initialization factorial

This isolated experiment tests whether the initialization of the compatible
Moss paths changes the finite-budget SineGRU result. The original SineGRU and
Moss sources are not modified.

## Locked conditions

| Field | Value |
|---|---:|
| Lattice | periodic 10 x 10 |
| SineGRU | H=64, K=5, A=4, D=8, G=8 |
| Trainable parameters | 56,540 in every arm |
| Samples per update | 100 |
| Adam updates | 500 |
| Learning rate | constant 5e-4 |
| Seed | 101 |
| Fresh evaluation | 2,000 samples in one full batch, seed 1901 |
| Complex phase | enabled |
| Marshall, U(1), C4v, parity | all disabled |
| Gradient and probability clipping | disabled |

## Factorial arms

| Arm | Recurrent compatible paths | Probability/phase heads |
|---|---|---|
| native_recurrent_native_heads | native SineGRU | native SineGRU |
| moss_recurrent_native_heads | untrained Moss H64 | native SineGRU |
| native_recurrent_moss_heads | native SineGRU | untrained Moss H64 |
| moss_recurrent_moss_heads | untrained Moss H64 | untrained Moss H64 |

The recurrent mapping is:

    candidate_hidden_kernel <- Moss MDPeriodic.W[8:, :]
    update_hidden_kernel    <- Moss MDPeriodic.Wg[8:, :]
    candidate_bias          <- Moss MDPeriodic.b
    update_bias             <- Moss MDPeriodic.bg
    merge_kernel            <- Moss MDPeriodic.Wmerge

The first eight rows of the original Moss candidate/update kernels are its
linear spin path and are not copied because SineGRU replaces that path with
SineKAN. All SineKAN-specific tensors are initialized natively and are bitwise
identical across the four arms.

The head mapping copies the untrained H64 Moss amplitude and phase Dense
kernels and biases. No trained Moss checkpoint is used.

## Partial-run boundary

The existing sinegru_moss_init_factorial_l10_seed101_gpu1_20260902 result root
contains only the native control produced before the full-batch evaluation
revision. Its saved evaluation belongs to the former batching protocol and
must not be combined with a future four-arm comparison. A resumed experiment
must use a new result root and run all four arms under this locked full-batch
protocol.

## Commands

Prepare the untrained Moss snapshot in the legacy environment:

    TF_USE_LEGACY_KERAS=1 MPLCONFIGDIR=/tmp/sinegru-moss-init-prep \
    /path/to/TKAN/TKAN/Env/MossTF217/bin/python -B \
      prepare_moss_initialization.py --output-dir initializations

Run tests:

    PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow \
    /path/to/TKAN/TKAN/Env/TKANQS/bin/python -B -m pytest \
      -p no:cacheprovider tests -q

Run and evaluate all four GPU arms:

    PYTHONDONTWRITEBYTECODE=1 KERAS_BACKEND=tensorflow \
    CUDA_VISIBLE_DEVICES=1 \
    /path/to/TKAN/TKAN/Env/TKANQS/bin/python -u -B run_all.py \
      --initialization initializations/moss_h64_seed101_compatible_paths.npz \
      --initialization-manifest \
        initializations/moss_h64_seed101_compatible_paths.json \
      --output-root results/sinegru_moss_init_factorial_seed101_gpu1_20260902

Analyze and render figures with Python/matplotlib:

    MPLCONFIGDIR=/tmp/sinegru-moss-init-analysis \
    /path/to/TKAN/TKAN/Env/MossTF217/bin/python -B \
      analyze_results.py \
      --run-root results/sinegru_moss_init_factorial_seed101_gpu1_20260902

The analysis bundle includes complete curves, numerical summaries, factorial
contrasts, fresh checkpoint support/energy diagnostics, editable SVG/PDF
figures, 600-dpi PNG/TIFF figures, and QA records.
