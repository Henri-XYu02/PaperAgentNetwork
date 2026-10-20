#!/bin/bash
# Build the release archive of benchmark files and each task's chosen papers:
#   scripts/pack_benchmarks.sh [out.tar.gz]
# Unpack it from the repository root (README, section 1), then run
# scripts/fetch_benchmark_data.sh for the data it leaves out.
#
# It carries only what may be redistributed: the SkyDiscover and AutoLab
# benchmark files (Apache-2.0) with both licences and licenses/BENCHMARKS.md,
# which records their sources and PAN's changes. The ADRS datasets and CIFAR-10
# have no licence that allows it and are fetched from their sources instead.
# EinsteinArena problems are not part of the paper and are left out.
#
# `paper/pools/` holds each task's candidate papers and its saved choice of
# agents and reserves, and `paper/cache/tree` the method index of each chosen
# paper; with both, a run uses the paper's papers without paying for selection
# or indexing. Pools ship with paper ids and titles but without abstracts, which
# belong to each paper's authors or publisher; a run with a saved choice never
# reads them. Paper text and PDFs are left out: open-access papers are fetched
# again on first read, and PDFs added by hand have to be supplied by whoever
# runs the tasks.
set -euo pipefail
ROOT=$(realpath "$(dirname "$0")/..")
DATA=$(realpath "${PAN_DATA:-$ROOT/data}")
OUT=$(realpath -m "${1:-pan_benchmarks.tar.gz}")
SKIP=$(mktemp)
STAGE=$(mktemp -d)
trap 'rm -rf "$SKIP" "$STAGE"' EXIT
mkdir -p "$STAGE/paper"
cp -r "$ROOT/paper/pools" "$STAGE/paper/pools"
PY=$([ -x "$ROOT/.venv/bin/python" ] && echo "$ROOT/.venv/bin/python" || echo python3)
"$PY" - "$STAGE/paper/pools" <<'PY'
import json, sys
from pathlib import Path
def strip(value):
    if isinstance(value, dict):
        return {k: strip(v) for k, v in value.items() if k != "abstract"}
    if isinstance(value, list):
        return [strip(v) for v in value]
    return value
for path in Path(sys.argv[1]).glob("*.json"):
    path.write_text(json.dumps(strip(json.loads(path.read_text())), indent=1))
PY
{
  echo 'benchmarks/adrs_bench/llm_sql/evaluator/datasets'
  echo 'benchmarks/adrs_bench/cloudcast/evaluator/profiles'
  echo 'benchmarks/adrs_bench/cloudcast/evaluator/examples/config'
  echo 'benchmarks/adrs_bench/eplb/evaluator/expert-load.json'
  # Executables built on this host while calibrating AutoLab's CUDA tasks.
  (cd "$DATA" && find benchmarks/autolab_calib -type f -exec sh -c \
     'head -c 4 "$1" | grep -q ELF && echo "$1"' _ {} \;)
} > "$SKIP"
# build.log and measured.txt are calibrate_autolab.sh's output on this host.
tar -czhf "$OUT" --exclude='*.tmp' --exclude='__pycache__' --exclude='build.log' \
    --exclude='measured.txt' --exclude-from="$SKIP" \
    -C "$DATA" benchmarks/adaevolve_bench benchmarks/adrs_bench benchmarks/autolab_calib \
    -C "$ROOT" --transform 's|^licenses/|benchmarks/|' \
       licenses/LICENSE-skydiscover licenses/LICENSE-autolab licenses/BENCHMARKS.md \
       paper/cache/tree \
    -C "$STAGE" paper/pools
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
