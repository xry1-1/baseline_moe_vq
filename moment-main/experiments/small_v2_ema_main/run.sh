#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)
WORK=${WORK:-/hy-tmp/awei_moment_small_20261012}

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY=$PYTHON_BIN
elif [[ -x "$HERE/.venv/bin/python" ]]; then
  PY="$HERE/.venv/bin/python"
elif [[ -x "$REPO_ROOT/experiments/moment_small/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/experiments/moment_small/.venv/bin/python"
elif [[ -x "$WORK/envs/moment/bin/python" ]]; then
  PY="$WORK/envs/moment/bin/python"
else
  PY=python
fi

export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}

action=${1:-help}
if (($#)); then shift; fi

case "$action" in
  check|train|resume)
    [[ -f "$REPO_ROOT/momentfm/models/moment.py" ]] || {
      echo "Expected moment-main repository at $REPO_ROOT (missing momentfm/models/moment.py)." >&2
      exit 2
    }
    run_name=${RUN_NAME:-small-v2-ema-main-seed13}
    remaining=("$@")
    # Keep tee's path aligned with an explicitly supplied run name.
    for ((i=0; i<${#remaining[@]}; i++)); do
      case "${remaining[i]}" in
        --run-name)
          ((i+1<${#remaining[@]})) || { echo 'Missing --run-name value.' >&2; exit 2; }
          run_name=${remaining[i+1]}
          ;;
        --run-name=*) run_name=${remaining[i]#--run-name=} ;;
      esac
    done
    [[ "$run_name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || {
      echo 'RUN_NAME must start with a letter or number and contain only letters, numbers, _, . or -.' >&2
      exit 2
    }
    opts=(--run-name "$run_name" --device "${DEVICE:-cuda:0}"
      --precision "${PRECISION:-bfloat16}" --micro-batch "${MICRO_BATCH:-256}"
      --effective-batch "${EFFECTIVE_BATCH:-2048}" --workers "${WORKERS:-5}"
      --val-batch "${VAL_BATCH:-256}" --print-every "${PRINT_EVERY:-1000}"
      --save-every "${SAVE_EVERY:-1000}" --ema-decay "${EMA_DECAY:-0.99}")
    case "${EMA_UPDATE_ON_HIT:-1}" in
      1) opts+=(--ema-update-on-hit) ;;
      0) opts+=(--no-ema-update-on-hit) ;;
      *) echo 'EMA_UPDATE_ON_HIT must be 1 or 0.' >&2; exit 2 ;;
    esac
    if [[ "$action" == check ]]; then
      exec "$PY" -B -u "$HERE/train.py" check "${opts[@]}" "$@"
    fi
    mkdir -p "$HERE/records/$run_name"
    "$PY" -B -u "$HERE/train.py" "$action" "${opts[@]}" "$@" 2>&1 \
      | tee -a "$HERE/records/$run_name/train.log"
    ;;
  tensorboard)
    if [[ -n "${TB_PYTHON_BIN:-}" ]]; then
      TBPY=$TB_PYTHON_BIN
    elif [[ -x "$WORK/envs/tensorboard/bin/python" ]]; then
      TBPY="$WORK/envs/tensorboard/bin/python"
    else
      TBPY=$PY
    fi
    port=${TB_PORT:-6015}
    [[ "$port" =~ ^[0-9]{1,5}$ ]] && ((10#$port>=1 && 10#$port<=65535)) || {
      echo 'TB_PORT must be an integer between 1 and 65535.' >&2
      exit 2
    }
    mkdir -p "$HERE/tensorboard"
    echo "TensorBoard: http://127.0.0.1:$port  logdir=$HERE/tensorboard"
    exec "$TBPY" -m tensorboard.main --logdir "$HERE/tensorboard" --host 127.0.0.1 \
      --port "$port" --reload_interval 15 --load_fast=false \
      --samples_per_plugin=scalars=200000 "$@"
    ;;
  help|-h|--help)
    echo 'Usage: bash run.sh {check|train|resume|tensorboard} [arguments]'
    echo 'Defaults: RUN_NAME=small-v2-ema-main-seed13 MICRO_BATCH=256 EFFECTIVE_BATCH=2048 WORKERS=5'
    echo 'EMA_UPDATE_ON_HIT=1 EMA_DECAY=0.99; switch 0 refreshes every 5000 successful optimizer steps.'
    echo 'TensorBoard: TB_PORT=6015, host=127.0.0.1'
    ;;
  *)
    echo "Unknown action: $action. Expected check, train, resume or tensorboard." >&2
    exit 2
    ;;
esac
