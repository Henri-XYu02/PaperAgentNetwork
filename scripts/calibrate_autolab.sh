#!/usr/bin/env bash
# Build and time AutoLab's own baseline solve.cu on this machine.
#
# AutoLab's verifier scores against HARDCODED anchors measured on the authors'
# hardware (ntt: baseline 109.8ms, human reference 1.28ms) and never re-measures
# them:
#
#     speedup = baseline / your_ms
#     reward  = min(1, 0.5 * log(speedup) / log(baseline/reference))
#
# So running outside Harbor is only defensible if this machine reproduces their
# baseline. This script measures the offset. An offset near 1.0 means scores are
# directly comparable; anything else is the correction to disclose.
#
# Usage:  bash scripts/calibrate_autolab.sh            # all four CUDA tasks
#         GPU=6 TASKS=ntt_butterfly_cuda bash scripts/calibrate_autolab.sh
set -uo pipefail

RAW=https://raw.githubusercontent.com/autolabhq/autolab/main/tasks
API=https://api.github.com/repos/autolabhq/autolab/contents/tasks
OUT=${OUT:-/tmp/autolab_calib}
GPU=${GPU:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
             | sort -t, -k2 -rn | head -1 | cut -d, -f1)}
TASKS=${TASKS:-"ntt_butterfly_cuda msm_pippenger_bls12_381_cuda icp_correspondence_step_cuda huffman_canonical_decode_cuda"}

echo "GPU $GPU: $(nvidia-smi -i "$GPU" --query-gpu=name,memory.free --format=csv,noheader)"
echo

RESULTS="$OUT/measured.txt"; mkdir -p "$OUT"; : > "$RESULTS"

for t in $TASKS; do
  d="$OUT/$t"; mkdir -p "$d"
  # List the environment dir rather than assuming its contents: tasks carry
  # extra headers (icp needs kdtree.h) and a fixed list silently breaks them.
  files=$(curl -fsSL "$API/$t/environment" \
          | python3 -c "import json,sys; [print(x['name']) for x in json.load(sys.stdin) if x['type']=='file']")
  for f in $files; do curl -fsSL "$RAW/$t/environment/$f" -o "$d/$f"; done
  curl -fsSL "$RAW/$t/task.toml" -o "$d/task.toml"
  # The task's own problem statement. It was never fetched, so every CUDA task
  # was registered with no description beyond scoring mechanics — which is why
  # paper retrieval for a Huffman decoder returned an LLM-accelerator survey.
  curl -fsSL "$RAW/$t/instruction.md" -o "$d/instruction.md" || true

  ( cd "$d" && make >/dev/null 2>"$d/build.log" ) || { echo "$t BUILD FAILED (see $d/build.log)"; continue; }
  bin=$(grep -E "^TARGET" "$d/Makefile" | awk '{print $3}')
  # The baseline solve.cu is unmodified, so --benchmark reproduces the anchor.
  out=$(cd "$d" && CUDA_VISIBLE_DEVICES="$GPU" timeout 900 "./$bin" --benchmark 2>&1 | tail -1)
  ms=$(echo "$out" | grep -oE "(time_ms|median_ms)=[0-9.]+" | head -1 | cut -d= -f2)
  echo "$t $ms" >> "$RESULTS"
  printf "%-34s measured %s ms\n" "$t" "${ms:-FAILED}"
done

echo
python3 - "$OUT" <<'PY'
import math, re, sys
from pathlib import Path
out = Path(sys.argv[1])
print(f"{'task':<34}{'theirs':>9}{'ours':>10}{'offset':>9}{'reward cost':>13}")
for line in (out / "measured.txt").read_text().splitlines():
    name, ms = line.split()
    toml = (out / name / "task.toml").read_text()
    scores = [float(m) for m in re.findall(r"^score\s*=\s*([0-9.]+)", toml, re.M)]
    if len(scores) < 2:
        continue
    base, ref = scores[0], scores[1]
    ours, offset = float(ms), float(ms) / scores[0]
    # What a human-reference-quality solution would score here, given the offset.
    got = min(1.0, 0.5 * math.log(base / (ref * offset)) / math.log(base / ref))
    print(f"{name:<34}{base:>9.2f}{ours:>10.2f}{offset:>8.3f}x{got - 0.5:>+12.4f}")
print("\noffset 1.000 = this machine reproduces their baseline exactly;")
print("'reward cost' = score lost by the hardware difference at reference quality.")
PY
