#!/usr/bin/env bash
set -euo pipefail
V1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
PY="${PY:-$WORK/envs/moment/bin/python}"
RUN_NAME="${RUN_NAME:-vq-vae-small-v1-epoch1-01}"
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscore or hyphen.' >&2
  exit 2
fi
test -x "$PY"
test -f "$V1_ROOT/configs/model_small.json"
test -f "$V1_ROOT/cache_reader/moment_base/data/cache.py"
if [[ -z "${CACHE:-}" ]]; then
  test -s "$WORK/base_a800_cache_path.txt"
  CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
fi
test -f "$CACHE/COMPLETE.json"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$V1_ROOT/source:$V1_ROOT/cache_reader${PYTHONPATH:+:$PYTHONPATH}"
if [[ -L "$V1_ROOT/logs" ]]; then
  echo 'logs must be a real directory inside this experiment version.' >&2
  exit 2
fi
mkdir -p "$V1_ROOT/logs"
"$PY" -B -u "$V1_ROOT/train.py" \
  --cache "$CACHE" \
  --run "$V1_ROOT/runs/$RUN_NAME" --epochs 1 \
  --effective-batch "${EFFECTIVE_BATCH:-2048}" --micro-batch "${MICRO_BATCH:-256}" \
  --workers "${DATA_WORKERS:-5}" --checkpoint-every 100 \
  --precision bfloat16 --device cuda:0 "$@" \
  2>&1 | tee -a "$V1_ROOT/logs/$RUN_NAME.console.log"
