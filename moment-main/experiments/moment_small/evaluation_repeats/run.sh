#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
EXP=$(dirname -- "$HERE")
WORK=/hy-tmp/awei_moment_small_20261012
RUN_NAME=${RUN_NAME:-small-paper-seed13}
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid RUN_NAME' >&2; exit 2; }
PY=${PYTHON_BIN:-$EXP/.venv/bin/python}
[[ -x "$PY" ]] || { echo "Training Python missing: $PY" >&2; exit 2; }
BASE="$EXP/evaluation-results/$RUN_NAME"
ACTION=${1:-all}
if [[ "$ACTION" == collect ]]; then
  exec "$PY" "$HERE/aggregate.py" --base "$BASE"
fi
SEED=${EVAL_SEED:-14}
case "$SEED" in 14|15|16|17) ;; *) echo 'EVAL_SEED must be 14,15,16,17' >&2; exit 2 ;; esac
case "$ACTION" in check|plan) OP=plan ;; all) OP=all ;; *) echo 'Use check, all or collect' >&2; exit 2 ;; esac
CACHE=${MOMENT_CACHE:-}
[[ -n "$CACHE" ]] || CACHE=$(tr -d '\r\n' < "$WORK/base_a800_cache_path.txt")
CHECKPOINT=${CHECKPOINT:-$EXP/checkpoints/$RUN_NAME/checkpoint_best.pt}
OUTPUT="$BASE/selected-best-repeat-seed${SEED}-01"
DEVICE=${DEVICE:-cuda:0}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
"$PY" "$HERE/aggregate.py" --base "$BASE" --check-only --checkpoint "$CHECKPOINT"
mkdir -p "$OUTPUT"
if [[ "$OP" == plan ]]; then
  exec "$PY" -u "$HERE/run_selected_downstream.py" plan --cache "$CACHE" \
    --checkpoint "$CHECKPOINT" --output "$OUTPUT" --device "$DEVICE" --seed "$SEED"
fi
exec 9>"$OUTPUT/launcher.lock"
flock -n 9 || { echo "Repeat already running: $OUTPUT" >&2; exit 2; }
printf 'running\n' > "$OUTPUT/eval.status"
set +e
"$PY" -u "$HERE/run_selected_downstream.py" all --cache "$CACHE" \
  --checkpoint "$CHECKPOINT" --output "$OUTPUT" --device "$DEVICE" --seed "$SEED" 2>&1 | tee -a "$OUTPUT/console.log"
PIPE_RESULTS=("${PIPESTATUS[@]}")
RESULT=${PIPE_RESULTS[0]}
if [[ "$RESULT" == 0 && "${PIPE_RESULTS[1]}" != 0 ]]; then RESULT=${PIPE_RESULTS[1]}; fi
set -e
if [[ "$RESULT" == 0 ]]; then printf 'complete\n' > "$OUTPUT/eval.status"; else printf 'failed (exit=%s)\n' "$RESULT" > "$OUTPUT/eval.status"; fi
# Serialize refreshes so simultaneous completions still publish five runs.
if ! "$PY" "$HERE/aggregate.py" --base "$BASE"; then
  echo 'Aggregate verification failed; inspect selected-best-five-runs-01/results/runs.csv' >&2
  [[ "$RESULT" != 0 ]] || RESULT=4
fi
exit "$RESULT"
