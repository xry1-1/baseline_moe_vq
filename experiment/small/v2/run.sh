#!/usr/bin/env bash
set -euo pipefail

V2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
PY="${PY:-$WORK/envs/moment/bin/python}"
RUN_NAME="${RUN_NAME:-vq-small-v2-01}"
stage="${1:-}"
case "$stage" in
  inspect|train|resume) shift ;;
  *) echo 'Usage: bash run.sh {inspect|train|resume} [args...]' >&2; exit 2 ;;
esac
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscores or hyphens.' >&2
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "Python is missing or not executable: $PY" >&2
  exit 2
fi
if [[ -z "${CACHE:-}" ]]; then
  CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
fi
if [[ ! -f "$CACHE/COMPLETE.json" ]]; then
  echo "Prepared cache is missing COMPLETE.json: $CACHE" >&2
  exit 2
fi
args=(--run "$V2_ROOT/runs/$RUN_NAME" --effective-batch "${EFFECTIVE_BATCH:-2048}"
      --micro-batch "${MICRO_BATCH:-256}" --workers "${DATA_WORKERS:-5}")
cache_args=(--cache "$CACHE" --expected-cache 87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2)
if [[ "$stage" == inspect ]]; then
  exec "$PY" -B -u "$V2_ROOT/train.py" --inspect "${args[@]}" "$@" "${cache_args[@]}"
fi
if [[ "$stage" == resume ]]; then
  args+=(--resume)
fi
if [[ -L "$V2_ROOT/logs" ]]; then
  echo 'logs must be a real directory inside this experiment.' >&2
  exit 2
fi
mkdir -p "$V2_ROOT/logs"
"$PY" -B -u "$V2_ROOT/train.py" "${args[@]}" "$@" "${cache_args[@]}" \
  2>&1 | tee -i -a "$V2_ROOT/logs/$RUN_NAME.console.log"
