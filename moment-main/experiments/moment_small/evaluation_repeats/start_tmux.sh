#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXP=$(dirname -- "$HERE")
WORK=/hy-tmp/awei_moment_small_20261012
RUN_NAME=${RUN_NAME:-small-paper-seed13}
PY=${PYTHON_BIN:-$EXP/.venv/bin/python}
BASE="$EXP/evaluation-results/$RUN_NAME"
CACHE=${MOMENT_CACHE:-$(tr -d '\r\n' < "$WORK/base_a800_cache_path.txt")}
CHECKPOINT=${CHECKPOINT:-$EXP/checkpoints/$RUN_NAME/checkpoint_best.pt}
DEVICE=${DEVICE:-cuda:0}
command -v tmux >/dev/null
command -v flock >/dev/null
"$PY" "$HERE/aggregate.py" --base "$BASE" --check-only --checkpoint "$CHECKPOINT"
ENV=("PYTHON_BIN=$PY" "RUN_NAME=$RUN_NAME" "MOMENT_CACHE=$CACHE" "CHECKPOINT=$CHECKPOINT"
     "DEVICE=$DEVICE" "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}")
for seed in 14 15 16 17; do
  session="small-main-test-s${seed}"
  if tmux has-session -t "=$session" 2>/dev/null; then echo "Already running: $session"; continue; fi
  env "${ENV[@]}" "EVAL_SEED=$seed" bash "$HERE/run.sh" check
done
"$PY" -c 'import json,shutil,sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.loads((p/"selected-best-01/plan.json").read_text()); need=4*sum(g["estimated_bytes"] for g in d["groups"])+1024**3; free=shutil.disk_usage(p).free; print(f"disk free={free:,} estimated four-run reserve={need:,}"); assert free>=need,"Insufficient disk for four parallel evaluations"' "$BASE"
for seed in 14 15 16 17; do
  session="small-main-test-s${seed}"
  if tmux has-session -t "=$session" 2>/dev/null; then continue; fi
  tmux new-session -d -s "$session" env "${ENV[@]}" "EVAL_SEED=$seed" bash "$HERE/run.sh" all
done
"$PY" "$HERE/aggregate.py" --base "$BASE"
printf '\nSummary: %s/selected-best-five-runs-01/results\n' "$BASE"
tmux list-sessions
