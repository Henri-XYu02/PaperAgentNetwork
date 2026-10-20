#!/bin/bash
# Run PAN on tasks one after another, one run per task:
#
#   scripts/run_lane.sh <lane-name> task:cap [task:cap ...]
#
# Start several lanes in the background for parallel runs (README, "Running
# several tasks"). Never put the same task in two lanes that run at once: run
# directories are named by the second a run starts, so two runs of one task
# starting together would share a directory.
#
# Environment: PAN_PYTHON (interpreter, default `python`), LOGDIR (default
# logs/pan), PAPERS (3), MODEL (gpt-5.6-luna), JUDGE (gpt-5-mini), BUDGET
# (12M gross input tokens per run). Each run is also capped at 6 hours.
cd "$(dirname "$0")/.." || exit 1
PY=${PAN_PYTHON:-python}
lane=$1; shift
LOGDIR=${LOGDIR:-logs/pan}; mkdir -p "$LOGDIR"
for spec in "$@"; do
  t=${spec%%:*}; n=${spec#*:}
  echo "[$lane] $t cap=$n $(date '+%F %T')"
  timeout --kill-after=60 21600 "$PY" scripts/run_pan.py --task "$t" --max-evaluations "$n" \
    --budget "${BUDGET:-12000000}" --papers "${PAPERS:-3}" --model "${MODEL:-gpt-5.6-luna}" \
    --judgement-model "${JUDGE:-gpt-5-mini}" > "$LOGDIR/pan_$t.log" 2>&1
  echo "[$lane] $t exit=$? $(date '+%F %T')"
done
echo "[$lane] DONE $(date '+%F %T')"
