#!/bin/sh
set -eu

RUN_TAG=${1:?usage: sh scripts/run_all_sequential.sh RUN_TAG}
PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
PYTHON_BIN="$PROJECT_DIR/../../Env/TKANQS/bin/python"
PLOT_PYTHON=/usr/bin/python3
RESULTS_DIR="$PROJECT_DIR/results"
RUN_ROOT="$RESULTS_DIR/$RUN_TAG"
MPLCONFIGDIR="$PROJECT_DIR/.matplotlib"
export MPLCONFIGDIR

mkdir -p "$RESULTS_DIR"
mkdir -p "$MPLCONFIGDIR"
mkdir "$RUN_ROOT"

"$PYTHON_BIN" -B "$PROJECT_DIR/verify_sources.py"

for option_id in \
  option_01_independent_init \
  option_02_wide_spline \
  option_03_sine_phase_head \
  option_04_shallow_sine \
  option_05_wide_sine \
  option_06_hybrid \
  option_07_deep_sine
do
  option_dir="$RUN_ROOT/$option_id"
  mkdir "$option_dir"
  CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow "$PYTHON_BIN" -B \
    "$PROJECT_DIR/run_experiment.py" \
    --option "$option_id" \
    --output-root "$RUN_ROOT" \
    > "$option_dir/run.log" 2>&1
  "$PLOT_PYTHON" -B \
    "$PROJECT_DIR/plot_single.py" \
    --option "$option_id" \
    --run-root "$RUN_ROOT" \
    >> "$option_dir/run.log" 2>&1
done

printf '%s\n' "$RUN_ROOT"
