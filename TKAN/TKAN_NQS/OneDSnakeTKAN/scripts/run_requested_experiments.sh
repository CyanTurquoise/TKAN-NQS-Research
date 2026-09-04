#!/bin/sh

RUN_TAG=${1:-$(date +%Y%m%d_%H%M%S)}
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_DIR/../../Env/TKANQS/bin/python"
RUN_ROOT="$PROJECT_DIR/results/$RUN_TAG"

mkdir -p "$RUN_ROOT/heisenberg" "$RUN_ROOT/j1j2"

CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_experiment.py" \
  --system heisenberg \
  --output "$RUN_ROOT/heisenberg" \
  > "$RUN_ROOT/heisenberg/run.log" 2>&1 &
HEISENBERG_PID=$!

CUDA_VISIBLE_DEVICES=1 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
  "$PROJECT_DIR/run_experiment.py" \
  --system j1j2 \
  --output "$RUN_ROOT/j1j2" \
  > "$RUN_ROOT/j1j2/run.log" 2>&1 &
J1J2_PID=$!

wait "$HEISENBERG_PID"
HEISENBERG_STATUS=$?
wait "$J1J2_PID"
J1J2_STATUS=$?

if [ "$HEISENBERG_STATUS" -ne 0 ]; then
  exit "$HEISENBERG_STATUS"
fi
if [ "$J1J2_STATUS" -ne 0 ]; then
  exit "$J1J2_STATUS"
fi

printf '%s\n' "$RUN_ROOT"
