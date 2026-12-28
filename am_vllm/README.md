# Serving Attention Matching (AM) compacted KV caches in vLLM (2026-12-22)

Goal: serve Attention Matching caches (Zweiger et al. 2026, arXiv 2602.16284; this repository, base commit 2020f6d) with vLLM
(batched sampling, thinking mode) instead of the authors' HF `model.generate` loop, so they can be evaluated with ordinary vLLM
evaluators. Tested with torch 2.8.0, transformers 4.57.1, vLLM 0.11.0 (`requirements-vllm.txt`), Qwen3-4B, one A100-80GB.
No installed package was edited; vLLM is extended by a KV connector and a monkeypatch defined in `am_vllm.py`.

## What an AM cache is and how it is placed in vLLM

Per layer and KV head the authors store keys `C_k` (a subset of the original post-RoPE keys, each with its original RoPE
rotation), refit values `C_v` and a per-key bias `beta`, used as `softmax_j(q·k_j·scale + beta_j)`. Heads in one layer are
padded to the layer's longest head with `beta = -inf`; layers can have different lengths. Tokens after the compacted prefix get
RoPE positions `T, T+1, ...` (T = original context length; `models/cache.py`, `rope_base = T - max_compacted_len`).

`am_vllm.py` reproduces this:

1. **Placement.** Every prompt = `P` placeholder tokens + the question tokens. `P` = longest compacted layer, rounded up to a
   multiple of the block size (16). The KV connector `AMCompactedConnector` reports the
   placeholders as an external cache hit and writes the compacted keys/values into their KV blocks. All layers/heads are padded to
   `P` with zero keys/values and `beta = -inf` (zero attention weight).
2. **Positions.** vLLM prefills the question from position `P`. RoPE depends only on relative position, so each stored key is
   re-rotated by `RoPE(P - T)` (pure rotation, in float64, with the inverse frequencies of the HF config that made the cache,
   including YaRN; the YaRN magnitude factor already in the key is untouched). Then `q(P+j)·k' = q(T+j)·k`. Qwen3 applies the
   q/k RMSNorm before RoPE (checked in `models/qwen3/modeling_qwen3.py`), so stored keys are plain rotated vectors.
3. **beta**, two interchangeable implementations (validated against each other and against HF below):
   - `impl='augment'` (recommended, FlashAttention): each attention head is widened from 128 to 160 channels; queries get a 1 in
     channel 128, stored prefix keys carry `beta/scale` there (padding: `-1e4/scale`), all computed tokens 0. Then
     `scale*q'.k' = scale*q.k + beta` exactly, and the output keeps the first 128 channels. Implemented by patching vLLM's
     `Qwen3Attention` (`_install_augment_patch`).
   - `impl='flex'`: FlashAttention has no additive bias, so the engine runs with `VLLM_ATTENTION_BACKEND=FLEX_ATTENTION`.
   `FlexAttentionImpl.forward` is replaced (class attribute) by a wrapper that sets a per-layer `score_mod` adding
   `beta[layer][q_head // group, logical_kv]` when the logical kv index is `< P` (0 for question/generated tokens). The
   physical-to-logical kv conversion uses the backend's own block-table inverse (`physical_to_logical`, `doc_ids`).
   By default beta is rounded to bfloat16, because the authors' generation casts beta to the model dtype.

**Cascade attention is disabled by default.** Every request here shares the same long prefix (the P placeholder slots), which
makes vLLM 0.10.2/0.11.0 use cascade attention for the shared part. With it on we observed degenerate repetition loops in long
sampled generations (also without AM, e.g. a long document in the system prompt); with `disable_cascade_attn=True` they
disappeared. `make_am_llm` therefore passes `disable_cascade_attn=True` unless you pass it yourself or set `VLLM_CASCADE=1`.
Cascade attention is only a speed optimization (same math), so disabling it changes speed (about 1.2-1.3x slower decoding in our
runs), not the intended outputs. The validation below (2026-12-23) predates this default; its teacher-forced and 256-token greedy
comparisons did not show the loops, which appeared in long (thousands of tokens) sampled thinking outputs.

Constraints: one cache served at a time per engine (all requests must start with the `P` placeholders); a different cache can be
swapped in without restarting (`swap_am_cache`, needs `VLLM_ENABLE_V1_MULTIPROCESSING=0`, same RoPE config, padded length `<= P`
of the engine; create the engine with `num_tokens=` the largest P you need). Standard attention only (no sliding-window layers),
single GPU. The engine must have the same RoPE scaling as the cache (`make_am_llm` passes `hf_overrides={'rope_scaling': ...}`
from the cache file; the connector asserts it).

## Files

| file | purpose |
| --- | --- |
| `am_export.py` | runs the authors' compaction on one context (QuALITY article or `--context-file`) and saves `cache.pt` |
| `am_vllm.py` | KV connector, FlexAttention beta patch, `make_am_llm`, `swap_am_cache`, `prepare_prefix` |
| `am_infer.py`, `job_infer.sh` | inference only: questions from a JSONL file (or stored in the cache) -> generations JSONL |
| `am_generate_example.py` | minimal 5-sample thinking-mode generation from a cache |
| `cpu_check_rerotation.py` | CPU check of the re-rotation/padding math inside the authors' HF model |
| `validate_am_vllm.py`, `job_validate.sh` | GPU validation vLLM vs the authors' HF path |
| `results/` | caches, raw validation outputs, `report_*.json`, `cpu_check_rerotation.json` |

## Usage

Environment (in every job):
```bash
pip install -r am_vllm/requirements-vllm.txt   # on top of the repository's own requirements
export VLLM_ENABLE_V1_MULTIPROCESSING=0     # needed for swap_am_cache (in-process engine); also makes runs repeatable
cd am_vllm                                  # the scripts find the repository root as the parent folder (or set AM_REPO)
```

Export (one GPU); same flags as the authors' `run_qa_evaluation.py`:
```bash
python am_export.py --out cache.pt --dataset quality --article-idx 0 \
  --method highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy --algorithm-config best --query-config ss-plus-repeat \
  --ratio 0.1 --budget head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json --max-ratio-per-head 0.75 \
  --max-model-len 131072          # = YaRN factor 3.2; omit for native RoPE
python am_export.py --out cache.pt --context-file my_context.txt ...   # any text as the context
```
The file holds the per-layer keys/values/beta exactly as `compact_kv_cache` returned them, `original_seq_len`, per-head lengths,
the context token ids and text, the RoPE config, method settings, timings and the dataset questions (if any).

Inference only, as a job (one GPU; one engine per cache; outputs `OUT_DIR/<cache>.jsonl` + `.meta.json`):
```bash
bash job_infer.sh OUT_DIR cache_0.pt cache_1.pt ...                       # questions stored in each cache (e.g. QuALITY)
AM_INFER_ARGS="--questions my_questions.jsonl --n 1 --temperature 0" bash job_infer.sh OUT_DIR cache.pt
python am_infer.py --help                                                  # all options (sampling, --no-thinking, --limit, --impl)
```
`--questions` lines are `{"id", "question", "options"?}` (formatted with the authors' `format_question`) or `{"id", "prompt"}`
(raw text that follows the compacted context). Each output line has the prompt, the n generations, finish reasons and, for
multiple choice, the parsed choices and the gold label.

Serve from your own code:
```python
from am_vllm import make_am_llm, swap_am_cache          # sets VLLM_ATTENTION_BACKEND=FLEX_ATTENTION itself
llm, P, placeholder = make_am_llm('cache.pt', impl='augment', max_model_len=16384, gpu_memory_utilization=0.6)
ids = tok.encode(question_prompt, add_special_tokens=False)       # text that FOLLOWS the context, e.g. '<|im_start|>user\n...'
outs = llm.generate([{'prompt_token_ids': placeholder + ids}], SamplingParams(n=5, temperature=0.6, top_p=0.95, top_k=20, max_tokens=8192))
swap_am_cache(llm, 'next_cache.pt')                          # next article, same engine
```
The compacted context already contains the system prompt and the user turn with the article (authors' `format_context`, ending
`<|im_end|>\n`); the question prompt is the next chat turn (authors' `format_question`, thinking ON by default). To plug into an
existing evaluator, render its chat as usual, verify the rendered text starts with the cache's `formatted_context`, and pass
`placeholder + ids(rendered[len(formatted_context):])`.

## Validation

One A100-80GB, 2026-12-23. `results/` keeps the comparison reports (`report_A.json`, `report_B.json`) and the CPU check; the
raw outputs are committed too; only the caches themselves (about 300 MB each) are not. What is in `results/` and `logs/`:

| path | content |
| --- | --- |
| `results/report_A.json`, `results/report_B.json` | the comparison numbers in the table below |
| `results/hf_A.pt`, `results/hf_B.pt` | HF reference: question tokens, teacher-forced log-probs, greedy outputs (AM, beta = 0, full context) |
| `results/vllm_A/`, `results/vllm_B/` | vLLM outputs per mode: `am` (flex), `am_aug` (augment), `*_zero` (beta = 0), `full` / `full_flash` (uncompacted context), `swap` |
| `results/vllm_A_pool2k/` | timing run with a smaller KV pool |
| `results/cpu_check_rerotation.json` | CPU check of the re-rotation/padding math |
| `logs/validation_A100.log` | log of the validation job (local paths replaced) |

Recompute the reports from the committed outputs on CPU (no GPU, no cache needed; `--cache` is only a label there):
```bash
python validate_am_vllm.py compare --hf results/hf_A.pt --vllm-dir results/vllm_A --out report_A.json --cache cache_A.pt
```
Full rerun on one GPU (exports the caches, then HF and vLLM runs; stages with existing outputs are skipped):
`bash job_validate.sh B A`.

Caches (exported with the authors' code, Qwen3-4B, ratio 0.1, `optimized_agnostic.json` budgets, max ratio per head 0.75):
- **A** QuALITY article 0, `highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy` + `ss-plus-repeat`, `--max-model-len 131072`
  (YaRN 3.2). T = 6,563 tokens, padded P = 4,928 slots, 14 questions.
- **B** QuALITY article 1, `highest_attn_keys_rms_nnls2_-3_3_lsq` + `context-prefill`, native RoPE. T = 5,933, P = 4,464, 16 questions
  (mean finite-beta head length 615: the 10 % budget is nonuniform across layers, and vLLM pads every layer to the longest one).

Reference: the authors' HF path (`models/qwen3` + `CompactedPrefixCache`, sdpa, bf16, same RoPE), authors' `format_question`
prompts with thinking ON. Teacher-forced (TF) = log-probs of every question token and of the first 64 tokens of the HF greedy
answer; greedy = 256 tokens. Noise floor = the same comparison with the ORIGINAL uncompacted context given as text to HF and to
vLLM (no AM involved). Metrics: top-1 = vLLM rank-1 token equals HF argmax; |Δlp| = |log-prob difference| of the target token.

| comparison (vs the HF path) | A: TF top-1 question / continuation | A: \|Δlp\| mean (max), continuation | B: TF top-1 question / continuation | B: \|Δlp\| mean (max), continuation | greedy-256 identical A / B | greedy common prefix (tokens) A / B |
|---|---|---|---|---|---|---|
| vLLM AM, impl=flex (FlexAttention + score_mod) | 98.5 % / 98.9 % | 0.010 (0.35) | 97.8 % / 99.2 % | 0.009 (0.26) | 3/14 / 1/16 | 135 / 125 |
| vLLM AM, impl=augment (FlashAttention, beta in key channel) | 98.7 % / 99.1 % | 0.012 (0.50) | 98.3 % / 99.1 % | 0.009 (0.28) | 0/14 / 0/16 | 117 / 92 |
| vLLM AM after swap_am_cache (engine built for cache C, P = 5,120) | 98.8 % / 98.6 % | 0.012 (0.31) | – | – | 2/14 | 128 |
| noise floor: full context, vLLM Flex vs HF | 98.6 % / 98.7 % | 0.014 (1.26) | 99.0 % / 99.2 % | 0.010 (0.54) | 1/14 / 0/16 | 82 / 80 |
| noise floor: full context, vLLM FlashAttention vs HF | 98.6 % / 99.0 % | 0.011 (0.35) | 99.1 % / 99.1 % | 0.010 (0.44) | 0/14 / 2/16 | 98 / 101 |
| beta set to 0 in vLLM (Flex), vs HF **with** beta | 4.6 % / 6.8 % | 7.93 (22.1) | 0.4 % / 0.5 % | 11.4 (25.2) | 0/14 / 0/16 | 0 / 0 |

- The AM path in vLLM agrees with the authors' HF path as closely as vLLM agrees with HF on the uncompacted context (same top-1
  rates, same or smaller log-prob differences); question-position mean |Δlp| is 0.059 (A) / 0.046 (B) vs 0.080 / 0.067 for the
  noise floor. Greedy 256-token thinking outputs are rarely identical even without compaction (0–2 of 14–16); the common
  prefix with AM (92–135 tokens) is as long as or longer than the noise floor (80–101).
- beta matters: zeroing it changes the prediction at almost every position (top-1 0.4–7 %); in HF itself, beta vs beta=0
  changes a target log-prob by up to 28.8 (B) / 32.6 (A). The beta=0 runs agree with HF beta=0 less tightly (top-1 46–90 %),
  similarly for both vLLM implementations: without beta the model is far from its normal operating point on these teacher-forced
  tokens (taken from the HF run with beta), so small numeric differences flip the argmax more often. It is an ablation only.
- flex vs augment inside vLLM: TF top-1 agreement 99.2 % (A and B), greedy common prefix 154 (A) / 95 (B) tokens.
- Non-finite log-probs: 0 at every compared position in every run; no missing positions.
- CPU check (`results/cpu_check_rerotation.json`): fp32 emulation of the vLLM layout (re-rotation + padding) inside the authors' HF
  model matches their layout to 2.7e-4 (native) / 6.0e-4 (YaRN) in log-prob, top-1 100 %; without re-rotation the difference is
  about 28. HF and vLLM YaRN inverse frequencies are identical.

Speed (greedy 256 tokens for 14–16 questions in one batch, A100, engine start-up excluded):

| run | A | B |
|---|---|---|
| AM, impl=augment (FlashAttention) | 4.2 s | 4.7 s |
| AM, impl=flex | 33.0 s | 44.5 s |
| AM, impl=flex, KV pool 2,048 instead of 8,192 blocks | 53.5 s | – |
| full context, FlashAttention | 4.2 s | 4.1 s |
| full context, FlexAttention | 40.2 s | 42.7 s |

FlexAttention in vLLM 0.11 on torch 2.8 is about 10× slower than FlashAttention, independent of AM and of the KV-pool size.
**Use `impl='augment'` for evaluation** (same accuracy as flex, FlashAttention speed); `impl='flex'` remains as an independent
cross-check. Engine start-up is 30–100 s (torch.compile; augment disables vLLM's compile cache because its key does not see the
patch), so serve consecutive contexts with `swap_am_cache` (validated with flex).

## Fixes made during validation (2026-12-23)

- FlexAttention kernel on A100 needed 197 KB shared memory with the score_mod (limit about 164 KB): `_install_flex_patch` caps
  BLOCK_M/N at `AM_FLEX_BLOCK` (32) and sets `num_stages = AM_FLEX_STAGES` (1). Tiling only.
- Prompt log-probs: vLLM fills its prompt-log-prob buffer only from `num_computed_tokens` on; the rows of the P placeholder tokens
  (written by the connector, never computed) were uninitialized memory, and detokenizing them raised `OverflowError`.
  `_install_logprobs_patch` initializes that buffer (token id 0, log-prob NaN, rank -1). Ignore prompt log-probs at the P
  placeholder positions; all computed positions are unchanged.
- `LLM.reset_prefix_cache()` returns None in vLLM 0.11; `swap_am_cache` now calls the in-process scheduler (returns success) and
  checks that no block hashes remain.

## Remaining limits

- One AM cache at a time per engine; every request must carry the P placeholders. Single GPU, Qwen3 (augment patches
  `Qwen3Attention`; flex works for any standard-attention model but was validated on Qwen3 only), no sliding-window layers.
- Physical prefix P is the longest compacted layer (here 75 % of T), so attention cost and KV memory scale with P, not with the
  average budget. augment additionally uses 160/128 = 1.25× KV memory.
- Both implementations round to bf16 like the authors' HF generation (keys after re-rotation; beta, or beta/scale for augment).
- Validated on 2 caches × 14–16 questions, greedy and teacher-forced; sampling (n=5, T=0.6) uses the same forward pass but was
  not separately compared with HF sampling (different RNG streams make that comparison uninformative).


## Default (2026-12-23)
`make_am_llm` now defaults to `impl='augment'` (validated at the HF noise floor on caches A/B, FlashAttention speed). Qwen3 only; the cache-swap test was run with `impl='flex'` only. Use `impl='flex'` for other models.
