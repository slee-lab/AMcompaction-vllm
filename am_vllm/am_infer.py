"""Inference only: answer questions from one AM compacted cache with vLLM and write the generations to JSONL.

  python am_infer.py --cache cache.pt --out answers.jsonl                      # the questions stored in the cache (e.g. QuALITY)
  python am_infer.py --cache cache.pt --questions my_questions.jsonl --out answers.jsonl --n 5 --temperature 0.6

--questions (optional), one JSON object per line, either
  {"id": ..., "question": "...", "options": ["...", ...]}   formatted with the authors' format_question (options optional), or
  {"id": ..., "prompt": "<|im_start|>user\\n..."}            raw text that FOLLOWS the compacted context (already chat-formatted).
The compacted context already holds the system prompt and the user turn with the document, closed by '<|im_end|>\\n'.
Output: one line per question with id, prompt, the n generations, finish reasons, and (multiple choice) parsed choices + gold.
Default sampling = Qwen3 thinking-mode defaults (T 0.6, top-p 0.95, top-k 20). One cache per run; see job_infer.sh for several.
"""
import argparse, json, os, sys, time
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get('AM_REPO', os.path.dirname(HERE)))

ap = argparse.ArgumentParser()
ap.add_argument('--cache', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--questions', help='JSONL of questions (default: the questions stored in the cache)')
ap.add_argument('--limit', type=int, help='only the first N questions')
ap.add_argument('--n', type=int, default=5); ap.add_argument('--temperature', type=float, default=0.6)
ap.add_argument('--top-p', type=float, default=0.95); ap.add_argument('--top-k', type=int, default=20)
ap.add_argument('--max-tokens', type=int, default=8192); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-thinking', action='store_true', help='format questions with enable_thinking=False')
ap.add_argument('--impl', default='augment', choices=['augment', 'flex'])
ap.add_argument('--max-model-len', type=int, default=16384); ap.add_argument('--gpu-memory-utilization', type=float, default=0.6)
a = ap.parse_args()

from am_vllm import make_am_llm, load_am_cache
from vllm import SamplingParams
from transformers import AutoTokenizer
from evaluation.utils import format_question, parse_model_choice

ck = load_am_cache(a.cache); tok = AutoTokenizer.from_pretrained(ck['model'])
qs = [json.loads(l) for l in open(a.questions)] if a.questions else list(ck.get('questions') or [])
qs = qs[:a.limit] if a.limit else qs
assert qs, 'no questions: pass --questions (the cache holds none)'
prompts = []
for i, q in enumerate(qs):
    q.setdefault('id', i)
    prompts.append(q['prompt'] if 'prompt' in q else
                   format_question(tok, q['question'], q.get('options'), ck['model'], enable_thinking=not a.no_thinking))
t0 = time.time()
llm, P, placeholder = make_am_llm(a.cache, impl=a.impl, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization)
t_init = time.time() - t0
sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=a.max_tokens, seed=a.seed)
t0 = time.time()
outs = llm.generate([dict(prompt_token_ids=placeholder + tok.encode(p, add_special_tokens=False)) for p in prompts], sp)
t_gen = time.time() - t0
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, 'w') as f:
    for q, p, o in zip(qs, prompts, outs):
        r = dict(id=q['id'], prompt=p, outputs=[c.text for c in o.outputs], finish_reasons=[c.finish_reason for c in o.outputs])
        if q.get('options'):
            r['choices'] = [parse_model_choice(c.text, max_options=len(q['options'])) for c in o.outputs]
            if 'gold_label' in q: r['gold_label'] = q['gold_label']
        f.write(json.dumps(r) + '\n')
meta = dict(cache=os.path.abspath(a.cache), original_context_tokens=ck['original_seq_len'], padded_prefix_P=P, n_questions=len(qs),
            sampling=dict(n=a.n, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k, max_tokens=a.max_tokens, seed=a.seed),
            thinking=not a.no_thinking, impl=a.impl, engine_init_s=round(t_init, 1), generate_s=round(t_gen, 1))
json.dump(meta, open(a.out + '.meta.json', 'w'), indent=1); print(json.dumps(meta))
