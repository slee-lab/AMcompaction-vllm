#!/bin/bash
# Inference only, one GPU: answer questions from one or more existing AM caches with vLLM (am_infer.py, one engine per cache).
# Usage: bash job_infer.sh OUT_DIR CACHE.pt [CACHE.pt ...]          (extra am_infer.py flags via AM_INFER_ARGS, e.g.
#        AM_INFER_ARGS="--questions q.jsonl --n 1 --temperature 0" bash job_infer.sh out cache.pt)
# Writes OUT_DIR/<cache name>.jsonl and .meta.json; caches whose output exists are skipped.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd); OUT=$1; shift; mkdir -p "$OUT"
export VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=/tmp/am_triton_$$ VLLM_CACHE_ROOT=/tmp/am_vllm_$$ TORCHINDUCTOR_CACHE_DIR=/tmp/am_inductor_$$
for C in "$@"; do
  O="$OUT/$(basename "${C%.pt}").jsonl"; [ -f "$O" ] && { echo "skip $O"; continue; }
  python "$D/am_infer.py" --cache "$C" --out "$O" $AM_INFER_ARGS
done
rm -rf /tmp/am_triton_$$ /tmp/am_vllm_$$ /tmp/am_inductor_$$
