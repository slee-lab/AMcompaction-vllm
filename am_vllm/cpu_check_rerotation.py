"""CPU check (no GPU, no vLLM engine) of the position/padding math used by am_vllm.prepare_prefix, 2026-12-22.

Inside the authors' HF Qwen3 (attention-matching/models/qwen3) in float32 on CPU:
  reference : authors' CompactedPrefixCache with a synthetic nonuniform compacted cache (random key subsets of different lengths per
              head and layer, heads padded with beta=-inf like the authors, random beta), original_seq_len=T -> question at T, T+1, ...
  emulation : the layout we write into vLLM: every key re-rotated by RoPE(P - T), every layer padded to P (multiple of 16) with
              zero keys/values and beta=-inf, original_seq_len=P -> question at P, P+1, ...  (= vLLM physical positions)
  no-rotate : same as emulation but without the re-rotation (must differ: shows the check is sensitive)
Compares the question logits. Run for native RoPE and for YaRN factor 3.2 (the authors' --max-model-len 131072 setting).
Also compares HF vs vLLM YaRN inverse frequencies.
Usage: python cpu_check_rerotation.py [MODEL=Qwen/Qwen3-4B]
"""
import os, sys, math, json
import torch

AM_REPO = os.environ.get('AM_REPO', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AM_REPO); sys.path.insert(0, HERE)
os.chdir(AM_REPO)
torch.set_num_threads(32)
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3-4B'

from am_vllm import prepare_prefix, compute_P, rope_inv_freq
from models.cache import CompactedPrefixCache
from evaluation.utils import format_context, format_question
from transformers import AutoTokenizer, AutoConfig
from models.qwen3 import Qwen3ForCausalLM

from examples.qa_demo import ARTICLE
tok = AutoTokenizer.from_pretrained(MODEL)
res = {}
for name, rs in [('native', None), ('yarn3.2', {'rope_type': 'yarn', 'factor': 131072 / 40960, 'original_max_position_embeddings': 40960})]:
    kw = dict(dtype=torch.float32, attn_implementation='sdpa')
    if rs: kw['rope_scaling'] = rs
    model = Qwen3ForCausalLM.from_pretrained(MODEL, **kw).eval()
    ctx = format_context(tok, ARTICLE, model_name=MODEL)
    ids = tok(ctx, return_tensors='pt', add_special_tokens=False)['input_ids']
    T = ids.shape[1]
    with torch.no_grad():
        pkv = model(ids, use_cache=True).past_key_values
    g = torch.Generator().manual_seed(0)
    layers = []
    for li in range(len(pkv.layers)):
        K, V = pkv.layers[li].keys, pkv.layers[li].values                   # [1, KVH, T, D]
        kvh = K.shape[1]
        lens = torch.randint(T // 8, T // 2, (kvh,), generator=g)
        if li % 3 == 0: lens[:] = lens.max()
        tl = int(lens.max())
        Ks, Vs, Bs = [], [], []
        for h in range(kvh):
            idx = torch.sort(torch.randperm(T, generator=g)[: int(lens[h])]).values
            k = torch.zeros(tl, K.shape[-1]); v = torch.zeros(tl, K.shape[-1]); b = torch.full((tl,), float('-inf'))
            k[: len(idx)] = K[0, h, idx]; v[: len(idx)] = V[0, h, idx] * (1 + 0.3 * torch.randn(len(idx), 1, generator=g))
            b[: len(idx)] = torch.randn(len(idx), generator=g)
            Ks.append(k); Vs.append(v); Bs.append(b)
        layers.append((torch.stack(Ks)[None], torch.stack(Bs)[None], torch.stack(Vs)[None]))
    ck = dict(original_seq_len=T, keys=[l[0] for l in layers], beta=[l[1] for l in layers], values=[l[2] for l in layers])
    P = compute_P(ck, 16)
    cfg = AutoConfig.from_pretrained(MODEL); cfg.rope_scaling = rs
    q = format_question(tok, 'When did Verandia declare independence?', ['June 15, 1972', 'March 3, 1987', 'January 1, 2000', 'August 22, 1965'], MODEL)
    qids = tok(q, return_tensors='pt', add_special_tokens=False)['input_ids']
    n = qids.shape[1]

    def run(cache_layers, orig_len):
        cache = CompactedPrefixCache(tuple(cache_layers), original_seq_len=orig_len)
        t = cache.get_seq_length()
        with torch.no_grad():
            out = model(input_ids=qids, past_key_values=cache, cache_position=torch.arange(t, t + n),
                        attention_mask=torch.ones(1, t + n, dtype=torch.long), use_cache=True)
        return torch.log_softmax(out.logits[0].float(), -1)

    ref = run(layers, T)
    out = {}
    for tag, rot in (('emulation', True), ('no_rotate', False)):
        kv, beta = prepare_prefix(ck, cfg, P, beta_dtype='float32', kv_dtype=torch.float32, rotate=rot)
        lay = []
        for l, (x, b) in enumerate(zip(kv, beta)):
            kvh = b.shape[0]; d = x.shape[-1] // kvh
            k = x[0].view(P, kvh, d).permute(1, 0, 2)[None]; v = x[1].view(P, kvh, d).permute(1, 0, 2)[None]
            lay.append((k, b[None], v))
        lp = run(lay, P)
        out[tag] = dict(max_abs_logprob_diff=float((lp - ref).abs().max()),
                        top1_agree=float((lp.argmax(-1) == ref.argmax(-1)).float().mean()))
    # vLLM inverse frequencies for the same rope config
    if rs:
        from vllm.model_executor.layers.rotary_embedding.yarn_scaling_rope import YaRNScalingRotaryEmbedding
        e = YaRNScalingRotaryEmbedding.__new__(YaRNScalingRotaryEmbedding)
        e.base, e.rotary_dim, e.max_position_embeddings = cfg.rope_theta, cfg.head_dim, 40960
        e.beta_fast, e.beta_slow, e.extrapolation_factor = 32, 1, 1
        out['vllm_vs_hf_inv_freq_max_rel_diff'] = float(((e._compute_inv_freq(rs['factor']) - rope_inv_freq(cfg)).abs() / rope_inv_freq(cfg)).max())
    out.update(T=T, P=P, n_question_tokens=n)
    res[name] = out
    print(name, json.dumps(out), flush=True)
    del model
json.dump(res, open(os.path.join(HERE, 'results/cpu_check_rerotation.json'), 'w'), indent=1)
