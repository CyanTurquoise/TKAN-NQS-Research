#!/bin/sh

RUN_TAG=${1:-matched_l6_seed101_100steps}
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_DIR/../../Env/TKANQS/bin/python"
RUN_ROOT="$PROJECT_DIR/results/$RUN_TAG"

mkdir -p "$RUN_ROOT/rnn_h64" "$RUN_ROOT/tkan_h128"

CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_experiment.py" \
  --model rnn \
  --output "$RUN_ROOT/rnn_h64" \
  > "$RUN_ROOT/rnn_h64/run.log" 2>&1 &
RNN_PID=$!

CUDA_VISIBLE_DEVICES=1 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_experiment.py" \
  --model tkan \
  --output "$RUN_ROOT/tkan_h128" \
  > "$RUN_ROOT/tkan_h128/run.log" 2>&1 &
TKAN_PID=$!

wait "$RNN_PID"
RNN_STATUS=$?
wait "$TKAN_PID"
TKAN_STATUS=$?

if [ "$RNN_STATUS" -ne 0 ]; then
  exit "$RNN_STATUS"
fi
if [ "$TKAN_STATUS" -ne 0 ]; then
  exit "$TKAN_STATUS"
fi

printf '%s\n' "$RUN_ROOT"
