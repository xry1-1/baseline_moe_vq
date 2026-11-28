#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${HERE##*/}" in
  v2-hf) variant=hf ;;
  v2-ema) variant=ema ;;
  *) echo 'Place this launcher in experiment/small/v2-hf or v2-ema.' >&2; exit 2 ;;
esac
stage="${1:-}"
phase=(--through-epoch 1)
case "$stage" in
  -h|--help) echo 'Usage: bash run.sh {inspect|train|resume|epoch2} [trainer args...]'; exit 0 ;;
  inspect) phase+=(--inspect) ;;
  train) ;;
  resume) phase+=(--resume) ;;
  epoch2) phase=(--through-epoch 2 --resume) ;;
  *) echo 'Usage: bash run.sh {inspect|train|resume|epoch2} [trainer args...]' >&2; exit 2 ;;
esac
shift
for arg in "$@"; do
  case "${arg%%=*}" in
    --variant|--through-epoch|--epochs|--inspect|--resume|--run|--cache|--expected-cache)
      echo "Set the training phase with the action, the run with RUN_NAME, and the cache with CACHE: $arg" >&2
      exit 2
      ;;
  esac
done

WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
PY="${PY:-$WORK/envs/moment/bin/python}"
RUN_NAME="${RUN_NAME:-vq-small-v2-$variant-01}"
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscores or hyphens.' >&2
  exit 2
fi
run="$HERE/runs/$RUN_NAME"
if [[ -L "$HERE/runs" || -L "$run" ]]; then
  echo 'The runs directory and selected run must be regular directories.' >&2
  exit 2
fi
if [[ "$stage" == epoch2 && ! -s "$run/checkpoint_epoch1.pt" ]]; then
  echo "Epoch 2 requires the completed Epoch 1 checkpoint: $run/checkpoint_epoch1.pt" >&2
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "Python is missing or not executable: $PY" >&2
  exit 2
fi
if [[ -z "${CACHE:-}" ]]; then
  pointer="$WORK/base_a800_cache_path.txt"
  if [[ ! -s "$pointer" ]]; then
    echo "Set CACHE or provide the existing shared cache pointer: $pointer" >&2
    exit 2
  fi
  CACHE="$(cat "$pointer")"
fi
if [[ ! -f "$CACHE/COMPLETE.json" ]]; then
  echo "Prepared cache is missing COMPLETE.json: $CACHE" >&2
  exit 2
fi

defaults=(--effective-batch "${EFFECTIVE_BATCH:-2048}" --micro-batch "${MICRO_BATCH:-256}"
          --workers "${DATA_WORKERS:-5}")
if [[ "$variant" == ema ]]; then
  case "${EMA_UPDATE_ON_HIT:-}" in
    '') ;;
    1|true) defaults+=(--ema-update-on-hit) ;;
    0|false) defaults+=(--no-ema-update-on-hit) ;;
    *) echo 'EMA_UPDATE_ON_HIT must be 0, 1, false or true.' >&2; exit 2 ;;
  esac
  if [[ -n "${EMA_DECAY:-}" ]]; then
    defaults+=(--ema-decay "$EMA_DECAY")
  fi
fi
identity=(--variant "$variant" --run "$run" --cache "$CACHE"
          --expected-cache 87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
command=("$PY" -B -u "$HERE/train.py" "${defaults[@]}" "$@" "${identity[@]}" "${phase[@]}")
if [[ "$stage" == inspect ]]; then
  exec "${command[@]}"
fi

logs="$HERE/logs"
log="$logs/$RUN_NAME.console.log"
if [[ -L "$logs" || -L "$log" ]]; then
  echo 'The logs directory and selected log must be regular paths.' >&2
  exit 2
fi
mkdir -p "$logs"
"${command[@]}" 2>&1 | tee -i -a "$log"
