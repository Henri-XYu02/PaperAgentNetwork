#!/bin/bash
# Leave-one-out ablation and strong baseline on the eight ablation tasks.
#   scripts/run_ablations.sh <parallel> <config>...      e.g. scripts/run_ablations.sh 12 full single nopapers
# Configs (three runs each, 30-evaluation cap, 12M-token cap):
#   full         three agents, papers                      (the complete system)
#   single       one agent for the whole run, papers       (PAPERS=1, PAN_NO_REFILL=1)
#   nopapers     three agents, no paper instructions or retrieval tools
#   neither      one agent, no papers
#   uniform      round-robin turns, no retirement or reserve admission
#   norelay      no peer reports or reference programs
#   nopersist    a fresh agent session every turn
#   oepapers     OpenEvolve with the three selected papers' method indexes in its prompt
# MODEL sets the model for agents and for the controller's judgement calls (default gpt-5.6-luna).
# Set PAN_BEDROCK_KEYS to an IAM access-key CSV to call the model through Amazon Bedrock.
set -euo pipefail
cd "$(dirname "$0")/.."
LOGDIR=${LOGDIR:-logs/ablations}; mkdir -p "$LOGDIR"
parallel=$1; shift
TASKS="ada_signal autolab_adaptive_compression autolab_resnet_bit_flip ada_heilbronn_tri
       adrs_llm_sql ada_circle_square adrs_txn ada_heilbronn_convex"

run() {
  cfg=$1 t=$2 r=$3 log="$LOGDIR/${1}_${2}_${3}.log"
  M=${MODEL:-gpt-5.6-luna} papers=3
  export PAN_SHARED_WORKSPACE=1
  case $cfg in
    single)    papers=1; export PAN_NO_REFILL=1 ;;
    nopapers)  export PAN_NO_PAPERS=1 ;;
    neither)   papers=1; export PAN_NO_PAPERS=1 PAN_NO_REFILL=1 ;;
    uniform)   export PAN_UNIFORM=1 ;;
    norelay)   export PAN_NO_RELAY=1 ;;
    nopersist) export PAN_NO_PERSIST=1 ;;
  esac
  # Run directories are named by the second a run starts: space the starts out.
  flock "$LOGDIR/start.lock" sleep 2
  if [ "$cfg" = oepapers ]; then
    timeout --kill-after=60 21600 python -u scripts/skydiscover_bridge.py --algo openevolve --task "$t" \
      --max-evaluations 30 --replicate "${r#r}" --papers 3 --model "openai/$M" > "$log" 2>&1
  else
    timeout --kill-after=60 21600 python -u scripts/run_pan.py --task "$t" --max-evaluations 30 \
      --budget 12000000 --papers $papers --model "$M" --judgement-model "$M" > "$log" 2>&1
  fi
  echo "$cfg $t $r exit=$? $(date '+%F %T')" >> "$LOGDIR/queue.log"
}
export -f run; export LOGDIR
for cfg in "$@"; do for r in r1 r2 r3; do for t in $TASKS; do echo "$cfg $t $r"; done; done; done |
  xargs -P "$parallel" -L 1 bash -c 'run $0 $1 $2'
