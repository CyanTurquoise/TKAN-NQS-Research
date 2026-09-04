#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_DIR/../../Env/TKANQS/bin/python"
RUN_ROOT="$PROJECT_DIR/results/h118_vs_rnnh64_seed101_20260824"

mkdir -p "$PROJECT_DIR/.matplotlib"
export MPLCONFIGDIR="$PROJECT_DIR/.matplotlib"
mkdir "$RUN_ROOT"

"$PYTHON_BIN" -B "$PROJECT_DIR/verify_sources.py"

mkdir "$RUN_ROOT/tkan_h118"
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_arm.py" \
  --arm tkan_h118 \
  --output-root "$RUN_ROOT" \
  > "$RUN_ROOT/tkan_h118/run.log" 2>&1

mkdir "$RUN_ROOT/rnn_h64"
CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_arm.py" \
  --arm rnn_h64 \
  --output-root "$RUN_ROOT" \
  > "$RUN_ROOT/rnn_h64/run.log" 2>&1

/usr/bin/python3 -B "$PROJECT_DIR/compare_results.py" \
  --run-root "$RUN_ROOT" \
  >> "$RUN_ROOT/comparison.log" 2>&1

printf '%s\n' "$RUN_ROOT"
