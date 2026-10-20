#!/bin/bash
# Download the benchmark data the release archive cannot carry:
#
#   scripts/fetch_benchmark_data.sh
#
# The ADRS datasets are hosted by their authors on Hugging Face without a
# licence that allows redistribution, and CIFAR-10 has none either, so they are
# fetched from their sources, the same ones SkyDiscover's own setup uses. Every
# ADRS file is checked against the checksum of the copy the paper's runs used.
# Run it from the repository root after unpacking pan_benchmarks.tar.gz.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${PAN_DATA:-data}
ADRS="$DATA/benchmarks/adrs_bench"
[ -d "$ADRS" ] || { echo "no $ADRS: unpack pan_benchmarks.tar.gz first (README, section 1)"; exit 1; }

HF=https://huggingface.co/datasets
fetch() {  # fetch <url> <path under adrs_bench> <sha256>
  local out="$ADRS/$2"
  if [ -f "$out" ] && echo "$3  $out" | sha256sum -c --status; then echo "ok        $2"; return; fi
  mkdir -p "$(dirname "$out")"
  curl -fsSL -o "$out.part" "$1"
  echo "$3  $out.part" | sha256sum -c --status || { echo "checksum mismatch: $2 ($1)"; rm -f "$out.part"; exit 1; }
  mv "$out.part" "$out"; echo "fetched   $2"
}
fetch "$HF/f20180301/adrs-data/resolve/main/llm_sql/datasets/beer.csv" llm_sql/evaluator/datasets/beer.csv 4682ba58e198962b26725c3d7a67f7ac53118c183c771d3ad3d8db21c80581c3
fetch "$HF/f20180301/adrs-data/resolve/main/llm_sql/datasets/BIRD.csv" llm_sql/evaluator/datasets/BIRD.csv 2abc187b259c8aa0bf43acb0a4252b957a353af88b3842a622cbab845876b485
fetch "$HF/f20180301/adrs-data/resolve/main/llm_sql/datasets/movies.csv" llm_sql/evaluator/datasets/movies.csv 959ea9a5fce0be9cd5f4527d5e1e5da99c8ead9a598ac5a13554d754f79b3541
fetch "$HF/f20180301/adrs-data/resolve/main/llm_sql/datasets/PDMX.csv" llm_sql/evaluator/datasets/PDMX.csv 975c70d830ec04bcea184103062e5fedec19e32ef5fc50bced223d5622eefd61
fetch "$HF/f20180301/adrs-data/resolve/main/llm_sql/datasets/products.csv" llm_sql/evaluator/datasets/products.csv 465d51b3e9f88eda523454a45effe5ed33ef0e3078e6033ee1f9faa74954967b
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/profiles/cost.csv" cloudcast/evaluator/profiles/cost.csv b0f97b744b8f0ba464f1098975a25232f168ff8a2c12bfc09efb1c35e4453eac
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/profiles/throughput.csv" cloudcast/evaluator/profiles/throughput.csv e45ee4f0b4101bee184966aedf8efb1e83add7cb3737e172f8729eac00b19e27
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/examples/config/inter_agz.json" cloudcast/evaluator/examples/config/inter_agz.json e6f7de15894c79bca94907d0776c17414785e7395e0d369743022146bbc42df4
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/examples/config/inter_gaz2.json" cloudcast/evaluator/examples/config/inter_gaz2.json b40631902a840d17c8089ff93356e7b2542ca1c34e32d11c227eb8176e9bd0f9
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/examples/config/intra_aws.json" cloudcast/evaluator/examples/config/intra_aws.json 986e7d1f1b7d7186398ac13c1c4fe499a48a164d84a4a7ca8ff17cde3198be42
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/examples/config/intra_azure.json" cloudcast/evaluator/examples/config/intra_azure.json ac1d872c8f90b2496bf750b1c8a2b8500b2c74b3b1d2675dc9cc25413541a49f
fetch "$HF/f20180301/adrs-data/resolve/main/cloudcast/examples/config/intra_gcp.json" cloudcast/evaluator/examples/config/intra_gcp.json a4f3293f3e973b5c682f270dca8c008a485cecd9bc440d41e4364c196211cfae
fetch "$HF/abmfy/eplb-openevolve/resolve/main/expert-load.json" eplb/evaluator/expert-load.json d93580b3cb3e404a60237fa708271b360229a0c6fdfdd924a8ec4fdb440b71ad

# CIFAR-10 for autolab_resnet_bit_flip, from its official source. That server
# can be slow (about an hour here), so the download resumes where an
# interrupted one stopped, and the archive is checked against its published MD5.
CIFAR="$DATA/benchmarks/cifar10"
if [ -f "$CIFAR/cifar-10-batches-py/test_batch" ]; then
  echo "ok        cifar10"
else
  mkdir -p "$CIFAR"
  curl -fL -C - --retry 5 -o "$CIFAR/cifar-10-python.tar.gz" \
    https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  echo "c58f30108f718f92721af3b95e74349a  $CIFAR/cifar-10-python.tar.gz" | md5sum -c --status \
    || { echo "checksum mismatch: cifar-10-python.tar.gz; delete it and run again"; exit 1; }
  tar -xzf "$CIFAR/cifar-10-python.tar.gz" -C "$CIFAR" && rm "$CIFAR/cifar-10-python.tar.gz"
  echo "fetched   cifar10"
fi
