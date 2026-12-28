"""Minimal example: sample answers from an AM compacted cache with vLLM (5 samples, thinking mode), 2026-12-22.

  VLLM_ENABLE_V1_MULTIPROCESSING=0 python am_generate_example.py results/cache_A.pt [N_QUESTIONS=4]
(run on a GPU through ts; see README.md for the environment variables). Uses the questions stored in the cache file (QuALITY) and
the AM authors' question formatting; replace `question_prompts` with your own evaluator's prompts. The prompt text must be what
FOLLOWS the compacted context: the context already contains the system prompt and the user turn with the article, closed by
'<|im_end|>\\n', so the next turn starts with '<|im_start|>user\\n...'.
"""
import os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('AM_REPO', os.path.dirname(HERE)))
from am_vllm import make_am_llm, load_am_cache, swap_am_cache   # impl='augment' = FlashAttention path; impl='flex' sets FLEX_ATTENTION
from vllm import SamplingParams
from transformers import AutoTokenizer
from evaluation.utils import format_question, parse_model_choice

cache = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ck = load_am_cache(cache)
tok = AutoTokenizer.from_pretrained(ck['model'])
llm, P, placeholder = make_am_llm(cache, impl='augment', max_model_len=16384, gpu_memory_utilization=0.6)
qs = ck['questions'][:n]
question_prompts = [format_question(tok, q['question'], q['options'], ck['model']) for q in qs]   # thinking ON (default)
reqs = [dict(prompt_token_ids=placeholder + tok.encode(p, add_special_tokens=False)) for p in question_prompts]
sp = SamplingParams(n=5, temperature=0.6, top_p=0.95, top_k=20, max_tokens=4096, seed=0)    # Qwen3 thinking-mode defaults
t0 = time.time()
outs = llm.generate(reqs, sp)
print(f'compacted prefix P={P} slots (original context T={ck["original_seq_len"]} tokens); {time.time() - t0:.1f}s')
for q, o in zip(qs, outs):
    picks = [parse_model_choice(c.text) for c in o.outputs]
    print(f'gold {q["gold_label"]}  sampled choices {picks}  | {q["question"][:80]}')
# swap_am_cache(llm, 'other_cache.pt')  # serve the next context without a new engine (same RoPE config, padded length <= P)
