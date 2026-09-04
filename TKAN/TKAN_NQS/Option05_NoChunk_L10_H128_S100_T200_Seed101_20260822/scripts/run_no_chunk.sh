#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_DIR/../../Env/TKANQS/bin/python"
RUN_DIR="$PROJECT_DIR/results/option05_no_chunk_seed101_20260822/option_05_wide_sine_no_chunk"

mkdir -p "$PROJECT_DIR/.matplotlib"
export MPLCONFIGDIR="$PROJECT_DIR/.matplotlib"

"$PYTHON_BIN" -B "$PROJECT_DIR/verify_sources.py"
mkdir -p "$RUN_DIR"

CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_experiment.py" \
  > "$RUN_DIR/run.log" 2>&1

/usr/bin/python3 -B "$PROJECT_DIR/compare_results.py" \
  --no-chunk-run "$RUN_DIR" \
  >> "$RUN_DIR/run.log" 2>&1

printf '%s\n' "$RUN_DIR"
