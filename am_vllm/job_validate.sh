#!/bin/bash
# 2026-12-22: export two AM caches with the authors' code and validate the vLLM serving path against their HF path (one ts GPU).
#   B: QuALITY article 1, highest_attn_keys_rms_nnls2_-3_3_lsq (not on-policy), context-prefill queries, ratio 0.1, Qwen3-4B
#      optimized_agnostic budgets, native RoPE                       (cheap; runs first)
#   A: QuALITY article 0, highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy ('fastest'), ss-plus-repeat, ratio 0.1, same budgets,
#      --max-model-len 131072 = YaRN factor 3.2
#   then: swap_am_cache test (engine made for cache C = article 2, swapped to A); modes per case: am am_zero full(flex) full_flash
# Usage: bash job_validate.sh [B A] on one GPU, inside an environment with requirements-vllm.txt   (stages whose output file exists are skipped)
# 2026-12-23 rerun (val3): prompt-logprob buffer fix and swap fix in am_vllm.py; extra timing run with a smaller KV pool;
#   new modes am_aug / am_aug_zero = impl='augment' (FlashAttention, beta in an extra key channel).
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=/tmp/am_triton_$$ VLLM_CACHE_ROOT=/tmp/am_vllm_$$ TORCHINDUCTOR_CACHE_DIR=/tmp/am_inductor_$$   # fresh compile caches (augment patches the model)
D=$(cd "$(dirname "$0")" && pwd)
R=$D/results; mkdir -p $R
cd $D
echo "start $(date) host $(hostname) GPU $CUDA_VISIBLE_DEVICES"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CASES=${@:-B A}
for C in $CASES; do
  start=$(date +%s)
  if [ ! -f $R/cache_$C.pt ]; then
    if [ $C = B ]; then
      python am_export.py --out $R/cache_B.pt --dataset quality --article-idx 1 --method highest_attn_keys_rms_nnls2_-3_3_lsq \
        --algorithm-config best --query-config context-prefill --ratio 0.1 --max-ratio-per-head 0.75 || continue
    else
      python am_export.py --out $R/cache_A.pt --dataset quality --article-idx 0 --method highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy \
        --algorithm-config best --query-config ss-plus-repeat --ratio 0.1 --max-ratio-per-head 0.75 --max-model-len 131072 || continue
    fi
  fi
  echo "== $C export done $(( $(date +%s) - start ))s"
  [ -f $R/hf_$C.pt ] || python validate_am_vllm.py hf --cache $R/cache_$C.pt --out $R/hf_$C.pt --n 16 --gen 256 --tf 64 || continue
  echo "== $C hf done $(( $(date +%s) - start ))s"
  mkdir -p $R/vllm_$C
  for M in am am_zero full full_flash am_aug am_aug_zero; do
    [ -f $R/vllm_$C/$M.pt ] && continue
    VLLM_ENABLE_V1_MULTIPROCESSING=0 python validate_am_vllm.py vllm --cache $R/cache_$C.pt --hf $R/hf_$C.pt --mode $M --out $R/vllm_$C/$M.pt \
      || { echo "== $C $M compiled mode failed; retry --eager"; VLLM_ENABLE_V1_MULTIPROCESSING=0 python validate_am_vllm.py vllm --cache $R/cache_$C.pt --hf $R/hf_$C.pt --mode $M --out $R/vllm_$C/$M.pt --eager; }
    echo "== $C vllm $M done $(( $(date +%s) - start ))s"
  done
  python validate_am_vllm.py compare --cache $R/cache_$C.pt --hf $R/hf_$C.pt --vllm-dir $R/vllm_$C --out $R/report_$C.json
done
# swap test: engine created with cache C (QuALITY article 2, YaRN 3.2, not on-policy, context-prefill), used, then swapped to A
if [ -f $R/hf_A.pt ] && [ ! -f $R/vllm_A/swap.pt ]; then
  [ -f $R/cache_C.pt ] || python am_export.py --out $R/cache_C.pt --dataset quality --article-idx 2 --method highest_attn_keys_rms_nnls2_-3_3_lsq \
      --algorithm-config best --query-config context-prefill --ratio 0.1 --max-ratio-per-head 0.75 --max-model-len 131072
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python validate_am_vllm.py vllm --cache $R/cache_A.pt --cache2 $R/cache_C.pt --hf $R/hf_A.pt --mode swap --out $R/vllm_A/swap.pt
  python validate_am_vllm.py compare --cache $R/cache_A.pt --hf $R/hf_A.pt --vllm-dir $R/vllm_A --out $R/report_A.json
fi
# speed: same AM greedy run with a 4x smaller KV pool (FlexAttention on torch 2.8 builds its block mask over the whole pool)
if [ -f $R/hf_A.pt ] && [ ! -f $R/vllm_A_pool2k/am.pt ]; then
  mkdir -p $R/vllm_A_pool2k
  VLLM_ENABLE_V1_MULTIPROCESSING=0 python validate_am_vllm.py vllm --cache $R/cache_A.pt --hf $R/hf_A.pt --mode am --kv-blocks 2048 --out $R/vllm_A_pool2k/am.pt
fi
rm -rf /tmp/am_triton_$$ /tmp/am_vllm_$$ /tmp/am_inductor_$$
echo "end $(date)"
