#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
TF_PYTHON="$PROJECT_DIR/../../Env/TKANQS/bin/python"
ANALYSIS_PYTHON="/usr/bin/python3"
MPLCONFIGDIR="$PROJECT_DIR/analysis-output/.matplotlib"
export MPLCONFIGDIR

mkdir -p "$MPLCONFIGDIR"
"$TF_PYTHON" -B "$PROJECT_DIR/verify_sources.py"

for seed in 101 102 103
do
    for arm in \
        original_bspline_1branch \
        z2_1branch_dropin \
        z2_1branch_full \
        z2_5branch_full \
        z2_5branch_layernorm \
        z2_5branch_pure_basis \
        z2_5branch_marshall
    do
        CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow \
            "$TF_PYTHON" -B "$PROJECT_DIR/run_experiment.py" \
            --arm "$arm" \
            --seed "$seed"
    done
done

"$ANALYSIS_PYTHON" -B "$PROJECT_DIR/analyze_results.py"
printf '%s\n' "$PROJECT_DIR/results"
