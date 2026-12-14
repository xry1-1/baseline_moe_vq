#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-/hy-tmp/awei_moment_small_20261012}
PY=${PY:-$WORK/envs/moment/bin/python}
TBPY=${TBPY:-$WORK/envs/tensorboard/bin/python}
NAME=${RUN_NAME:-moment-small-official-cache-01}
[[ $NAME =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid RUN_NAME.' >&2; exit 2; }
RUN="$HERE/runs/$NAME"
RECORD="$HERE/records/$NAME"
cd "$HERE/research"

case "${1:-help}" in
  check|train)
    if [[ -z "${CACHE:-}" ]]; then
      pointer="$WORK/base_a800_cache_path.txt"
      [[ -s "$pointer" ]] || { echo "Missing the existing A800 cache pointer: $pointer" >&2; exit 1; }
      CACHE=$(cat "$pointer")
    fi
    [[ -f "$CACHE/COMPLETE.json" ]] || { echo "Missing cache commit: $CACHE/COMPLETE.json" >&2; exit 1; }
    export MOMENT_CHECKPOINTS_DIR="$HERE/runs" MOMENT_RESULTS_DIR="$HERE/records" WANDB_DIR="$RECORD"
    export PYTHONPATH="$HERE/research:$HERE/adapter"
    export MOMENT_EXISTING_ORDERS="${MOMENT_EXISTING_ORDERS:-$HERE/../v2/runs/vq-small-v2-01/orders}"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    entry=("$PY" -B -u "$HERE/integration/train_cached.py" "$1" --cache "$CACHE" --run-name "$NAME")
    if [[ "$1" == check ]]; then
      exec "${entry[@]}"
    fi
    if [[ -e "$RUN" || -e "$RECORD" ]]; then
      echo "Run already exists. See $RUN and $RECORD; use a fresh RUN_NAME to restart from scratch." >&2
      exit 1
    fi
    mkdir -p "$HERE/records"
    mkdir "$RECORD"
    "${entry[@]}" --config-output "$RECORD/config.yaml" 2>&1 | tee "$RECORD/train.log"
    ;;
  tensorboard)
    "$TBPY" -c 'from tensorboard.summary.writer.event_file_writer import EventFileWriter'
    "$TBPY" -u "$HERE/tools/stream_training_scalars.py" --metrics "$RUN/metrics.jsonl" \
      --logdir "$HERE/tensorboard/$NAME" --follow &
    writer=$!
    trap 'kill "$writer" 2>/dev/null || true; wait "$writer" 2>/dev/null || true' EXIT
    "$TBPY" -m tensorboard.main --logdir "$HERE/tensorboard" --host 127.0.0.1 \
      --port "${TB_PORT:-6010}" --samples_per_plugin=scalars=150000 --reload_interval 5
    ;;
  *) echo 'Usage: bash run.sh {check|train|tensorboard}'; exit 2 ;;
esac
