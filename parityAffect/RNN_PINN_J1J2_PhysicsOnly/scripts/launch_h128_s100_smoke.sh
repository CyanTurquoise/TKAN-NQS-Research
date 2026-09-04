#!/bin/sh

RUN_TAG=${1:-$(date +%Y%m%d_%H%M%S)}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
EXPERIMENT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
BASE_ROOT=$(CDPATH= cd -- "$EXPERIMENT_ROOT/.." && pwd)
PYTHON_BIN=/path/to/envLists/TF/bin/python
RUN_ROOT="$EXPERIMENT_ROOT/results/h128_s100_smoke/$RUN_TAG"
ORIGINAL_ROOT="$RUN_ROOT/original"
PINN_ROOT="$RUN_ROOT/pinn"

ORIGINAL_SESSION="pinn_smoke_original_$RUN_TAG"
PINN_SESSION="pinn_smoke_modified_$RUN_TAG"
ORIGINAL_WATCH_SESSION="pinn_watch_original_$RUN_TAG"
PINN_WATCH_SESSION="pinn_watch_modified_$RUN_TAG"

mkdir -p "$ORIGINAL_ROOT" "$PINN_ROOT"

ORIGINAL_COMMAND="CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1 \"$PYTHON_BIN\" -B \"$BASE_ROOT/run_experiment.py\" --arms baseline --seeds 991 --sizes 2 --steps 1 --units 128 --adapter-hidden 139 --residual-init 0.001 --samples 100 --energy-sample-chunk 2 --bond-chunk 32 --eval-samples 100 --eval-chunk 2 --print-every 1 --output \"$ORIGINAL_ROOT\" > \"$ORIGINAL_ROOT/run.log\" 2>&1"

PINN_COMMAND="CUDA_VISIBLE_DEVICES=1 MPLCONFIGDIR=/tmp/matplotlib PYTHONUNBUFFERED=1 \"$PYTHON_BIN\" -B \"$EXPERIMENT_ROOT/run_experiment.py\" --lattice-size 2 --steps 1 --units 128 --adapter-hidden 139 --coupling-context 16 --residual-init 0.001 --arm baseline --seed 991 --samples 100 --energy-sample-chunk 2 --bond-chunk 32 --couplings 0.0 0.5 --variance-weight 0.01 --gradient-weight 0.001 --learning-rate 0.00005 --eval-samples 100 --eval-chunk 2 --print-every 1 --output \"$PINN_ROOT\" > \"$PINN_ROOT/run.log\" 2>&1"

ORIGINAL_WATCH_COMMAND="\"$PYTHON_BIN\" -B \"$EXPERIMENT_ROOT/watch_smoke.py\" --label original_parityAffect --gpu 0 --session \"$ORIGINAL_SESSION\" --run-log \"$ORIGINAL_ROOT/run.log\" --complete-file \"$ORIGINAL_ROOT/all_evaluations.json\" --output \"$ORIGINAL_ROOT\" --interval 5 > \"$ORIGINAL_ROOT/watcher_stdout.log\" 2>&1"

PINN_WATCH_COMMAND="\"$PYTHON_BIN\" -B \"$EXPERIMENT_ROOT/watch_smoke.py\" --label rnn_pinn_j1j2 --gpu 1 --session \"$PINN_SESSION\" --run-log \"$PINN_ROOT/run.log\" --complete-file \"$PINN_ROOT/result.json\" --output \"$PINN_ROOT\" --interval 5 > \"$PINN_ROOT/watcher_stdout.log\" 2>&1"

tmux new-session -d -s "$ORIGINAL_SESSION" -c "$BASE_ROOT" "$ORIGINAL_COMMAND"
tmux new-session -d -s "$PINN_SESSION" -c "$EXPERIMENT_ROOT" "$PINN_COMMAND"
tmux new-session -d -s "$ORIGINAL_WATCH_SESSION" -c "$EXPERIMENT_ROOT" "$ORIGINAL_WATCH_COMMAND"
tmux new-session -d -s "$PINN_WATCH_SESSION" -c "$EXPERIMENT_ROOT" "$PINN_WATCH_COMMAND"

echo "run=$RUN_ROOT"
echo "original_gpu=0 session=$ORIGINAL_SESSION watcher=$ORIGINAL_WATCH_SESSION"
echo "pinn_gpu=1 session=$PINN_SESSION watcher=$PINN_WATCH_SESSION"
