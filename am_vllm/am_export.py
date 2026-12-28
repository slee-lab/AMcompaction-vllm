"""Run the Attention Matching authors' compaction on one context and save the compacted cache for vLLM serving (2026-12-22).

Mirrors the cache-based path of attention-matching/evaluation/qa_evaluator.py (evaluate_compaction_on_article): same model loader
(YaRN when --max-model-len exceeds the native length), same chat formatting of the context (format_context: system prompt + user
turn holding the article), same target-size rule (article tokens * ratio + all non-article tokens), same method/algorithm/query
configs and per-head budget file, same vLLM instance for self-study query generation. The compaction math is the authors' code,
called unchanged. GPU only (run through ts).

Usage (from anywhere; the script chdirs into the authors' repo because their configs/data use relative paths):
  python am_export.py --out cache.pt --dataset quality --article-idx 0 \
      --method highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy --algorithm-config best --query-config ss-plus-repeat \
      --ratio 0.1 --budget head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json --max-ratio-per-head 0.75 \
      --max-model-len 131072
  python am_export.py --out cache.pt --context-file passage.txt ...      # any text as the context

Saved file (torch.save dict, format 'am_compacted_kv/v1'): keys/values/beta per layer exactly as returned by compact_kv_cache
(shapes [1, KVH, t_l, D] / [1, KVH, t_l]; heads padded inside a layer with beta=-inf), original_seq_len T, head_lengths [L, KVH]
(finite-beta keys), context token ids/text, rope_theta/rope_scaling, method settings, compaction stats subset and timings.
"""
import argparse
import json
import math
import os
import sys
import time

AM_REPO = os.environ.get('AM_REPO', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def setup(model_name, max_model_len=None, need_vllm=False):
    """Load the authors' HF model (YaRN if max_model_len exceeds the native length) and, if needed, their vLLM for self-study."""
    os.chdir(AM_REPO)
    if AM_REPO not in sys.path:
        sys.path.insert(0, AM_REPO)
    from evaluation.utils import load_model_and_tokenizer, initialize_vllm
    model, tok = load_model_and_tokenizer(model_name, 'cuda', None, max_model_len)
    vllm_model = initialize_vllm(model_name, max_model_len=max_model_len, gpu_memory_utilization=float(os.environ.get('AM_VLLM_UTIL', 0.5))) if need_vllm else None   # 12-24: lower for ~100k contexts on 80 GB (HF model + vLLM share one GPU)
    return model, tok, vllm_model


def make_method(method, algorithm_config, ratio, budget, max_ratio_per_head, query_config, chunking=None, chunk_size=4096):
    """The authors' compaction method object + query config, exactly as run_qa_evaluation.py builds them."""
    os.chdir(AM_REPO)
    if AM_REPO not in sys.path:
        sys.path.insert(0, AM_REPO)
    from evaluation.configs.utils import load_query_config, load_algorithm_config
    from compaction.compaction_methods.registry import get_compaction_method
    kwargs = dict(load_algorithm_config(algorithm_config, target_size=ratio)[method])
    if budget and budget != 'none':
        kwargs['precomputed_budget_path'] = budget
        kwargs['max_ratio_per_head'] = max_ratio_per_head
    if chunking and chunking != 'none':   # 2026-12-23: authors' chunked compaction (KV-based), as run_qa_evaluation.py --chunking
        kwargs['chunking'] = chunking; kwargs['chunk_size'] = chunk_size; kwargs['use_kv_based'] = True
    cm = get_compaction_method(method, method_kwargs=kwargs)
    assert cm.returns_cache(), f'{method} does not return a KV cache'
    return cm, kwargs, load_query_config(query_config)


def compact(model, tok, vllm_model, cm, kwargs, qc, article, ratio, model_name, system_prompt=None, max_model_len=None,
            seed=None, meta=None, method=None, algorithm_config=None, query_config=None):
    """Compact one context (the cache-based path of qa_evaluator.evaluate_compaction_on_article) and return the save dict."""
    import torch
    from evaluation.utils import extract_full_kv_cache, format_context, compute_article_indices
    from models.generate import get_sliding_layer_info
    sliding, _sw = get_sliding_layer_info(model)
    assert not sliding, 'sliding-window layers are not supported by the vLLM serving path'
    if seed is not None:
        import random, numpy as np
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    t0 = time.time()
    if cm.requires_preextracted_cache():
        seq_len, pkv, article_indices, formatted_context, _ = extract_full_kv_cache(
            model, tok, article, 'cuda', system_prompt=system_prompt, model_name=model_name)
    else:
        formatted_context = format_context(tok, article, system_prompt, model_name=model_name)
        seq_len = len(tok(formatted_context, add_special_tokens=False)['input_ids'])
        article_indices = compute_article_indices(tok, formatted_context, article)
        pkv = None
    article_len = len(article_indices)
    non_article = seq_len - article_len
    req = max(1, int(article_len * ratio)) if 0 < ratio < 1 else max(0, int(ratio))
    target = min(article_len, req) + non_article
    print(f'context {seq_len} tokens, article {article_len}, target {target}', flush=True)
    t_extract = time.time() - t0
    t1 = time.time()
    compacted, stats = cm.compact_kv_cache(
        past_key_values=pkv, target_size=target, indices=article_indices, query_config=qc, model=model, tokenizer=tok,
        formatted_context=formatted_context, compute_stats=False, verbose_logging=False, vllm_model=vllm_model,
        sliding_layer_indices=sliding)
    t_compact = time.time() - t1
    keys, values, betas, head_len = [], [], [], []
    for C1, beta, C2 in compacted:
        keys.append(C1.detach().cpu()); values.append(C2.detach().cpu()); betas.append(beta.detach().cpu())
        head_len.append(torch.isfinite(beta.detach().float().cpu()[0]).sum(-1))
    del compacted, pkv
    torch.cuda.empty_cache()
    cfg = model.config
    small_stats = {k: v for k, v in stats.items() if isinstance(v, (int, float, str, bool))}
    if isinstance(stats.get('query_generation'), dict):
        small_stats['query_generation'] = {k: v for k, v in stats['query_generation'].items() if isinstance(v, (int, float, str, bool))}
    ck = dict(
        format='am_compacted_kv/v1', model=model_name, rope_theta=float(cfg.rope_theta),
        rope_scaling=dict(cfg.rope_scaling) if getattr(cfg, 'rope_scaling', None) else None, max_model_len=max_model_len,
        original_seq_len=int(seq_len), context_token_ids=tok(formatted_context, add_special_tokens=False)['input_ids'],
        formatted_context=formatted_context, article_token_range=(article_indices.start, article_indices.stop),
        keys=keys, values=values, beta=betas, head_lengths=torch.stack(head_len),
        method=method, method_kwargs=kwargs, algorithm_config=algorithm_config, query_config=query_config,
        ratio=ratio, target_size=target, stats=small_stats,
        timings=dict(extract_s=t_extract, compaction_s=t_compact),
        dtypes=dict(keys=str(keys[0].dtype), values=str(values[0].dtype), beta=str(betas[0].dtype)))
    ck.update(meta or {})
    return ck


def summary(ck, out):
    tl = [k.shape[-2] for k in ck['keys']]
    return dict(out=out, layers=len(tl), T=ck['original_seq_len'], layer_len_min=min(tl), layer_len_max=max(tl),
                mean_head_len=float(ck['head_lengths'].float().mean()), compaction_s=round(ck['timings']['compaction_s'], 1),
                dtypes=ck['dtypes'], rope_scaling=ck['rope_scaling'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='Qwen/Qwen3-4B')
    ap.add_argument('--dataset', default='quality')
    ap.add_argument('--article-idx', type=int, default=0)
    ap.add_argument('--context-file', default=None, help='use this text file as the article instead of a dataset article')
    ap.add_argument('--system-prompt', default=None, help='default: authors\' default for the model')
    ap.add_argument('--method', default='highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy')
    ap.add_argument('--algorithm-config', default='best')
    ap.add_argument('--query-config', default='ss-plus-repeat')
    ap.add_argument('--ratio', type=float, default=0.1, help='fraction (0,1) of article tokens kept, or an absolute count >= 1')
    ap.add_argument('--budget', default='head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json',
                    help="per-head budget JSON (relative to the authors' repo) or 'none'")
    ap.add_argument('--max-ratio-per-head', type=float, default=0.75)
    ap.add_argument('--chunking', default=None, help="authors' chunking strategy (e.g. longhealth, fixed); KV-based")
    ap.add_argument('--chunk-size', type=int, default=4096)
    ap.add_argument('--max-model-len', type=int, default=None, help='as the authors\' --max-model-len (YaRN if > native)')
    ap.add_argument('--seed', type=int, default=None, help='optional torch/random seed before compaction')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    import torch
    t0 = time.time()
    cm, kwargs, qc = make_method(a.method, a.algorithm_config, a.ratio, a.budget, a.max_ratio_per_head, a.query_config, a.chunking, a.chunk_size)
    if a.context_file:
        article = open(a.context_file).read()
        meta = dict(title=os.path.basename(a.context_file), questions=[], dataset=None, article_idx=None, context_file=a.context_file)
    else:
        from evaluation.datasets import load_dataset
        art = load_dataset(a.dataset)[a.article_idx]
        article = art['article']
        meta = dict(title=art.get('title', ''), questions=art.get('questions', []), dataset=a.dataset, article_idx=a.article_idx, context_file=None)
    model, tok, vllm_model = setup(a.model, a.max_model_len, need_vllm=qc.get_method_config('self_study') is not None)
    t_load = time.time() - t0
    ck = compact(model, tok, vllm_model, cm, kwargs, qc, article, a.ratio, a.model, a.system_prompt, a.max_model_len, a.seed, meta,
                 a.method, a.algorithm_config, a.query_config)
    ck['timings'].update(load_s=t_load, total_s=time.time() - t0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(ck, out)
    print(json.dumps(summary(ck, out)), flush=True)


if __name__ == '__main__':
    main()
