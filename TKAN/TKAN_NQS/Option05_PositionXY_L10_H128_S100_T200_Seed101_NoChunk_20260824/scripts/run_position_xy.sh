#!/usr/bin/env bash
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$PROJECT/../../.." && pwd)"
TF_PYTHON="$ROOT/TKAN/Env/TKANQS/bin/python"
OUTPUT="$PROJECT/results/position_xy_l10_h128_s100_t200_seed101_20260824/option_05_position_xy"

mkdir -p "$OUTPUT"

"$TF_PYTHON" "$PROJECT/verify_sources.py"
"$TF_PYTHON" -m pytest -q "$PROJECT/tests"

CUDA_VISIBLE_DEVICES=0 KERAS_BACKEND=tensorflow \
    "$TF_PYTHON" "$PROJECT/run_experiment.py" 2>&1 | tee "$OUTPUT/run.log"

MPLCONFIGDIR="$PROJECT/.mplconfig" python3 "$PROJECT/analyze_results.py"
