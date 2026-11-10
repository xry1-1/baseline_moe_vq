#!/usr/bin/env bash
set -euo pipefail
V1_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK:-/hy-tmp/awei_moment_small_20261012}"
PY="${PY:-$WORK/envs/moment/bin/python}"
export WORK PY
PRETRAIN_RUN_NAME="${PRETRAIN_RUN_NAME:-vq-vae-small-v1-epoch1-01}"
DOWNSTREAM_NAME="${DOWNSTREAM_NAME:-downstream-01}"
CHECKPOINT="${CHECKPOINT:-$V1_ROOT/runs/$PRETRAIN_RUN_NAME/checkpoint_final.pt}"
ACTION="${1:-help}"
if [[ "$#" -gt 0 ]]; then shift; fi

case "$ACTION" in
  help|-h|--help)
    cat <<'HELP'
Usage: bash scripts/run_experiment.sh ACTION [extra arguments]
Actions:
  inspect     inspect the prepared cache and pretraining config
  pretrain    train one epoch, validate, build TRAIN-only memory bank
  resume      resume this pretraining run
  plan        plan downstream jobs and exclusions from the final checkpoint
  downstream  fit downstream heads, evaluate TEST, collect metrics
  test-only   evaluate previously fitted heads on TEST
  collect     verify and collect committed TEST metrics
Environment: WORK, PY, CACHE, CUDA_VISIBLE_DEVICES.
Run selection: PRETRAIN_RUN_NAME, DOWNSTREAM_NAME, CHECKPOINT.
Pretraining also uses MICRO_BATCH, EFFECTIVE_BATCH, DATA_WORKERS.
The legacy RUN_NAME variable is ignored by this unified wrapper.
Downstream accepts --checkpoint, --output-name, --device as extra arguments.
HELP
    ;;
  inspect) export RUN_NAME="$PRETRAIN_RUN_NAME"; exec bash "$V1_ROOT/run.sh" --inspect "$@" ;;
  pretrain) export RUN_NAME="$PRETRAIN_RUN_NAME"; exec bash "$V1_ROOT/run.sh" "$@" ;;
  resume) export RUN_NAME="$PRETRAIN_RUN_NAME"; exec bash "$V1_ROOT/run.sh" --resume "$@" ;;
  plan|downstream|test-only|collect)
    if [[ ! -x "$PY" ]]; then
      echo "Python executable missing: $PY" >&2
      exit 2
    fi
    if [[ -z "${CACHE:-}" ]]; then
      if [[ ! -s "$WORK/base_a800_cache_path.txt" ]]; then
        echo "Shared cache pointer missing: $WORK/base_a800_cache_path.txt; set CACHE explicitly." >&2
        exit 2
      fi
      CACHE="$(cat "$WORK/base_a800_cache_path.txt")"
    fi
    export CACHE
    OPERATION="$ACTION"
    if [[ "$ACTION" == downstream ]]; then OPERATION=all; fi
    exec "$PY" -B -u "$V1_ROOT/downstream/run_downstream.py" "$OPERATION" \
      --cache "$CACHE" --checkpoint "$CHECKPOINT" --output-name "$DOWNSTREAM_NAME" "$@"
    ;;
  *)
    echo "Unknown action: $ACTION. Use help." >&2
    exit 2
    ;;
esac
