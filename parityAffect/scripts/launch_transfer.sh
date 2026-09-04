#!/bin/sh

RUN_TAG=${1:-$(date +%Y%m%d_%H%M%S)}
MODE=${2:-}
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
EXPERIMENT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
PYTHON_BIN=${PARITY_AFFECT_PYTHON:-/path/to/envLists/TF/bin/python}
WATCH_INTERVAL=${PARITY_AFFECT_WATCH_INTERVAL:-60}
EMAIL_INTERVAL=${PARITY_AFFECT_EMAIL_INTERVAL:-10800}
MAIL_FROM=${PARITY_AFFECT_MAIL_FROM:-PRIVATE_SENDER_EMAIL}
MAIL_TO=${PARITY_AFFECT_MAIL_TO:-PRIVATE_RECIPIENT_EMAIL}
MUTT_CONFIG=${PARITY_AFFECT_MUTT_CONFIG:-/path/to/private-mutt-config}
FORMER_RESULTS_ROOT=${PARITY_AFFECT_FORMER_RESULTS_ROOT:-/path/to/HeisenbergRNN/Square/CodexRNNMoE_AFHeisenberg_P10_H128_NeelAblation_OneThird_FromL6_ProcessIsolated/results/raw/20260729_042501}
WATCH_MODE=${3:-${PARITY_AFFECT_WATCH_MODE:-}}
RUN_ROOT="$EXPERIMENT_ROOT/results/transfer/$RUN_TAG"
TRAIN_SESSION="parity_transfer_$RUN_TAG"
WATCH_SESSION="parity_watch_$RUN_TAG"

mkdir -p "$RUN_ROOT"

TRAIN_COMMAND="MPLCONFIGDIR=/tmp/matplotlib \"$PYTHON_BIN\" -B \"$EXPERIMENT_ROOT/orchestrate_transfer.py\" --output \"$RUN_ROOT\" $MODE > \"$RUN_ROOT/orchestrator.log\" 2>&1"
WATCH_COMMAND="\"$PYTHON_BIN\" -B \"$EXPERIMENT_ROOT/watch_transfer.py\" --output \"$RUN_ROOT\" --interval $WATCH_INTERVAL --email-interval $EMAIL_INTERVAL --sender $MAIL_FROM --recipient $MAIL_TO --mutt-config \"$MUTT_CONFIG\" --former-results-root \"$FORMER_RESULTS_ROOT\" $WATCH_MODE > \"$RUN_ROOT/watcher.log\" 2>&1"

tmux new-session -d -s "$TRAIN_SESSION" -c "$EXPERIMENT_ROOT" "$TRAIN_COMMAND"
tmux new-session -d -s "$WATCH_SESSION" -c "$EXPERIMENT_ROOT" "$WATCH_COMMAND"

echo "run=$RUN_ROOT"
echo "training_session=$TRAIN_SESSION"
echo "watcher_session=$WATCH_SESSION"
echo "email_recipient=$MAIL_TO"
