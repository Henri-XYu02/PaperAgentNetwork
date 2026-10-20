#!/bin/bash
# Unattended guard for a batch of PAN runs. Kills on objective triggers only:
#
#   LOGDIR=logs/myrun scripts/watchdog.sh &
#
# - a run whose run directory has not changed in STALL_MIN minutes (that run is
#   killed; its lane moves on to the next task);
# - free space under ROOT_FLOOR_MB on / or DATA_FLOOR_GB on PAN_DATA's volume,
#   or DEADLINE_H hours elapsed (everything is stopped).
# It exits when "$LOGDIR/queue.log" contains "ALL DONE". Token spend per run is
# already capped by run_pan.py's --budget.
cd "$(dirname "$0")/.." || exit 1
LOGDIR=${LOGDIR:-logs/pan}
LOG=$LOGDIR/watchdog.log
STALL_MIN=${STALL_MIN:-120}
ROOT_FLOOR_MB=${ROOT_FLOOR_MB:-300}
DATA_FLOOR_GB=${DATA_FLOOR_GB:-20}
DEADLINE_H=${DEADLINE_H:-30}
DATA_VOL=${PAN_DATA:-$(dirname "$0")/../data}
started=$(date +%s)
mkdir -p "$LOGDIR"

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
kill_all() {
  say "KILL ALL: $1"
  pkill -f "scripts/run_pan.py" 2>/dev/null
  pkill -f "scripts/run_lane.sh" 2>/dev/null
  exit 1
}

say "watchdog up (stall=${STALL_MIN}m root>${ROOT_FLOOR_MB}MB data>${DATA_FLOOR_GB}GB deadline=${DEADLINE_H}h)"
while true; do
  sleep 300
  if grep -q "ALL DONE" "$LOGDIR/queue.log" 2>/dev/null; then
    say "queue reported ALL DONE"; exit 0
  fi
  root_mb=$(df -Pm / | awk 'NR==2{print $4}')
  data_gb=$(df -PBG "$DATA_VOL" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}')
  [ "$root_mb" -lt "$ROOT_FLOOR_MB" ] && kill_all "/ down to ${root_mb}MB"
  [ -n "$data_gb" ] && [ "$data_gb" -lt "$DATA_FLOOR_GB" ] && kill_all "$DATA_VOL down to ${data_gb}GB"
  elapsed_h=$(( ($(date +%s) - started) / 3600 ))
  [ "$elapsed_h" -ge "$DEADLINE_H" ] && kill_all "hit the ${DEADLINE_H}h deadline"
  for pid in $(pgrep -f "python.* scripts/run_pan.py" 2>/dev/null); do
    task=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | sed -n 's/.*--task \([^ ]*\).*/\1/p')
    [ -n "$task" ] || continue
    # Not the task log: run_pan.py block-buffers it and flushes only at exit.
    # The run directory changes after every scored candidate and report.
    d=$(ls -dt runs/$task-relay/*/ 2>/dev/null | head -1)
    [ -n "$d" ] || continue
    if [ -z "$(find "$d" -maxdepth 3 -mmin "-${STALL_MIN}" -print -quit 2>/dev/null)" ]; then
      say "STALL: $task wrote nothing in ${STALL_MIN}m (pid $pid); killing it, its lane continues"
      kill "$pid" 2>/dev/null
    fi
  done
  say "ok: $(pgrep -cf 'python.* scripts/run_pan.py') running, / ${root_mb}MB, data ${data_gb:-?}GB, ${elapsed_h}h elapsed"
done
