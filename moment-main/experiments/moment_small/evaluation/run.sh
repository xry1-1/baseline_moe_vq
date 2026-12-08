#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXP=$(dirname -- "$HERE")
WORK=/hy-tmp/awei_moment_small_20261012
RUN_NAME=${RUN_NAME:-small-paper-seed13}
if [[ ! "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
  echo 'RUN_NAME must be a single run directory name' >&2; exit 2
fi
PY=${PYTHON_BIN:-$EXP/.venv/bin/python}
[[ -x "$PY" ]] || { echo "Training Python missing: $PY" >&2; exit 2; }
CACHE=${MOMENT_CACHE:-}
if [[ -z "$CACHE" ]]; then
  CACHE=$(tr -d '\r\n' < "$WORK/base_a800_cache_path.txt")
fi
CHECKPOINT=${CHECKPOINT:-$EXP/checkpoints/$RUN_NAME/checkpoint_best.pt}
OUTPUT=${EVAL_OUTPUT:-$EXP/evaluation-results/$RUN_NAME/selected-best-01}
DEVICE=${DEVICE:-cuda:0}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
ACTION=${1:-all}
case "$ACTION" in
  check|plan) OP=plan ;;
  all|collect) OP=$ACTION ;;
  *) echo "Usage: bash $HERE/run.sh {check|all|collect}" >&2; exit 2 ;;
esac
mkdir -p "$OUTPUT"
if [[ "$OP" != all ]]; then
  exec "$PY" -u "$HERE/run_selected_downstream.py" "$OP" --cache "$CACHE" \
    --checkpoint "$CHECKPOINT" --output "$OUTPUT" --device "$DEVICE"
fi
# A second runner must not overwrite the status/log of an active invocation.
exec 9>"$OUTPUT/launcher.lock"
flock -n 9 || { echo "Evaluation already running: $OUTPUT" >&2; exit 2; }
printf 'running\n' > "$OUTPUT/eval.status"
set +e
"$PY" -u "$HERE/run_selected_downstream.py" all --cache "$CACHE" \
  --checkpoint "$CHECKPOINT" --output "$OUTPUT" --device "$DEVICE" 2>&1 | tee -a "$OUTPUT/console.log"
PIPE_RESULTS=("${PIPESTATUS[@]}")
RESULT=${PIPE_RESULTS[0]}
if [[ "$RESULT" == 0 && "${PIPE_RESULTS[1]}" != 0 ]]; then
  RESULT=${PIPE_RESULTS[1]}
fi
set -e
if [[ "$RESULT" == 0 ]]; then
  printf 'complete\n' > "$OUTPUT/eval.status"
else
  printf 'failed (exit=%s)\n' "$RESULT" > "$OUTPUT/eval.status"
fi
exit "$RESULT"
