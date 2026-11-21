#!/usr/bin/env bash
set -euo pipefail

V1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
PY="${PY:-$WORK/envs/moment/bin/python}"
RUN_NAME="${RUN_NAME:-vq-moe-base-v1-01}"
MICRO_BATCH="${MICRO_BATCH:-16}"
stage="${1:-}"

case "$stage" in
  preflight|inspect|train|resume|plan|all|test-only|collect) shift ;;
  *)
    echo 'Usage: bash run.sh {preflight|inspect|train|resume|plan|all|test-only|collect} [args...]' >&2
    exit 2
    ;;
esac
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo 'RUN_NAME must contain only letters, digits, underscores or hyphens.' >&2
  exit 2
fi
if [[ ! -x "$PY" ]]; then
  echo "Python is missing or not executable: $PY" >&2
  exit 2
fi
if [[ "$stage" == preflight ]]; then
  exec "$PY" -B -u "$V1_ROOT/train.py" --preflight --micro-batch "$MICRO_BATCH" "$@"
fi
if [[ -z "${CACHE:-}" ]]; then
  CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
fi
if [[ ! -f "$CACHE/COMPLETE.json" ]]; then
  echo "Prepared cache is missing COMPLETE.json: $CACHE" >&2
  exit 2
fi
"$PY" -B - "$CACHE/COMPLETE.json" <<'PY'
import json
from pathlib import Path
import sys

marker = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = "87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2"
actual = marker.get("identity")
if actual != expected:
    sys.exit(f"Base comparison requires cache {expected}; found {actual!r} at {sys.argv[1]}")
PY

RUN="$V1_ROOT/runs/$RUN_NAME"
case "$stage" in
  plan|all|test-only|collect)
    exec "$PY" -B -u "$V1_ROOT/downstream/run_base_downstream.py" "$stage" \
      --checkpoint "$RUN/checkpoint_final.pt" \
      --workers "${DOWNSTREAM_WORKERS:-1}" "$@" --cache "$CACHE"
    ;;
esac

train_args=(--run "$RUN" --micro-batch "$MICRO_BATCH" --workers "${DATA_WORKERS:-5}")
if [[ "$stage" == inspect ]]; then
  exec "$PY" -B -u "$V1_ROOT/train.py" --inspect "${train_args[@]}" "$@" --cache "$CACHE"
fi
if [[ "$stage" == resume ]]; then
  train_args+=(--resume)
fi
if [[ -L "$V1_ROOT/logs" ]]; then
  echo 'logs must be a real directory inside this experiment.' >&2
  exit 2
fi
mkdir -p "$V1_ROOT/logs"
"$PY" -B -u "$V1_ROOT/train.py" "${train_args[@]}" "$@" --cache "$CACHE" \
  2>&1 | tee -i -a "$V1_ROOT/logs/$RUN_NAME.console.log"
