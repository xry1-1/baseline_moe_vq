#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXP=$(dirname -- "$HERE")
SESSION=${SESSION:-moment-small-main-test}
RUN_NAME=${RUN_NAME:-small-paper-seed13}
WORK=/hy-tmp/awei_moment_small_20261012
PY=${PYTHON_BIN:-$EXP/.venv/bin/python}
CACHE=${MOMENT_CACHE:-$(tr -d '\r\n' < "$WORK/base_a800_cache_path.txt")}
CHECKPOINT=${CHECKPOINT:-$EXP/checkpoints/$RUN_NAME/checkpoint_best.pt}
OUTPUT=${EVAL_OUTPUT:-$EXP/evaluation-results/$RUN_NAME/selected-best-01}
DEVICE=${DEVICE:-cuda:0}
command -v tmux >/dev/null
if tmux has-session -t "=$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2; exit 2
fi
ENV=("PYTHON_BIN=$PY" "RUN_NAME=$RUN_NAME" "MOMENT_CACHE=$CACHE"
     "CHECKPOINT=$CHECKPOINT" "EVAL_OUTPUT=$OUTPUT" "DEVICE=$DEVICE"
     "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}")
env "${ENV[@]}" bash "$HERE/run.sh" check
tmux new-session -d -s "$SESSION" env "${ENV[@]}" bash "$HERE/run.sh" all
printf 'Session: %s\nLog: %s/console.log\nMetrics: %s/results/metrics.csv\n' "$SESSION" "$OUTPUT" "$OUTPUT"
tmux list-sessions
