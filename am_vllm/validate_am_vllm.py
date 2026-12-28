"""Validate am_vllm (vLLM + FlexAttention + KV connector) against the AM authors' HF CompactedPrefixCache path, 2026-12-22.

Stages (each a separate process; the job script runs them in order):
  hf      --cache C.pt --out hf.pt     authors' Qwen3 (models/qwen3, sdpa, bf16, same RoPE/YaRN as the export) on the cache's own
                                        QuALITY questions (authors' format_question, thinking ON):
                                          am      : greedy G tokens + teacher-forced log-probs over question + first TF generated tokens
                                          am_zero : teacher-forced with beta=0 on real keys (padding stays -inf), same tokens
                                          full    : the ORIGINAL uncompacted context as text: greedy + teacher-forced (noise floor)
  vllm    --cache C.pt --hf hf.pt --mode am|am_zero|full --out v.pt
                                        same prompts in vLLM (FlexAttention): greedy G tokens + prompt_logprobs(20) on the HF tokens
  compare --cache C.pt --hf hf.pt --vllm-dir DIR --out report.json
Metrics: per position predicting the next token: top-1 agreement (vLLM rank-1 vs HF argmax), |logprob diff| of the target token,
max |logprob diff| over vLLM's top-20 tokens; greedy: identical token sequences and common-prefix length.
"""
import argparse, json, math, os, sys, time
import torch

AM_REPO = os.environ.get('AM_REPO', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
TOPK_HF = 200


def prompts_for(ck, tok, n):
    sys.path.insert(0, AM_REPO)
    from evaluation.utils import format_question
    qs = ck['questions'][:n]
    return [tok(format_question(tok, q['question'], q.get('options'), ck['model']), add_special_tokens=False)['input_ids'] for q in qs]


def topk_rows(logits):
    lp = torch.log_softmax(logits.float(), -1)
    v, i = lp.topk(TOPK_HF, -1)
    return lp, v.cpu(), i.int().cpu()


def stage_hf(a):
    os.chdir(AM_REPO); sys.path.insert(0, AM_REPO); sys.path.insert(0, HERE)
    from am_vllm import load_am_cache
    from evaluation.utils import load_model_and_tokenizer
    from models.cache import CompactedPrefixCache
    ck = load_am_cache(a.cache)
    model, tok = load_model_and_tokenizer(ck['model'], 'cuda', None, ck.get('max_model_len'))
    assert (dict(model.config.rope_scaling) if model.config.rope_scaling else None) == ck['rope_scaling'], (model.config.rope_scaling, ck['rope_scaling'])
    dev, dt = 'cuda', next(model.parameters()).dtype
    qids = prompts_for(ck, tok, a.n)
    ctx = ck['context_token_ids']; T = ck['original_seq_len']; assert len(ctx) == T
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]

    def am_layers(zero):
        out = []
        for k, b, v in zip(ck['keys'], ck['beta'], ck['values']):
            b = b.to(dev)
            if zero:
                b = torch.where(torch.isfinite(b.float()), torch.zeros_like(b), b)
            out.append((k.to(dev, dt), b.to(dt), v.to(dev, dt)))    # same casts as models/generate.py
        return tuple(out)

    def am_cache(zero=False):
        return CompactedPrefixCache(am_layers(zero), original_seq_len=T)

    res = dict(T=T, questions=qids, am=[], am_zero=[], full=[], eos=eos)
    t0 = time.time()
    with torch.no_grad():
        for qi, q in enumerate(qids):
            inp = torch.tensor([q], device=dev)
            # ---- AM greedy (as generate_with_compacted_cache, but do_sample=False) ----
            c = am_cache(); t = c.get_seq_length(); n = inp.shape[1]
            g = model.generate(input_ids=inp, attention_mask=torch.ones(1, t + n, dtype=torch.long, device=dev), past_key_values=c,
                               cache_position=torch.arange(t, t + n, device=dev), max_new_tokens=a.gen, do_sample=False,
                               temperature=None, top_p=None, top_k=None, eos_token_id=eos, pad_token_id=eos[0])
            gen = g[0, n:].tolist()
            seq = q + gen[: a.tf]
            rec = dict(gen=gen, seq=seq)
            for tag, zero in (('am', False), ('am_zero', True)):
                c = am_cache(zero); t = c.get_seq_length(); s = torch.tensor([seq], device=dev)
                o = model(input_ids=s, past_key_values=c, cache_position=torch.arange(t, t + len(seq), device=dev),
                          attention_mask=torch.ones(1, t + len(seq), dtype=torch.long, device=dev), use_cache=True)
                lp, v, i = topk_rows(o.logits[0, :-1])
                tgt = torch.tensor(seq[1:], device=dev)
                r = dict(rec) if tag == 'am' else dict(seq=seq)
                r.update(top_v=v, top_i=i, tgt_lp=lp.gather(1, tgt[:, None])[:, 0].cpu())
                res[tag].append(r)
            # ---- full uncompacted context as text ----
            full = torch.tensor([ctx + q], device=dev)
            g = model.generate(input_ids=full, attention_mask=torch.ones_like(full), max_new_tokens=a.gen, do_sample=False,
                               temperature=None, top_p=None, top_k=None, eos_token_id=eos, pad_token_id=eos[0])
            fgen = g[0, full.shape[1]:].tolist()
            fseq = q + fgen[: a.tf]
            s = torch.tensor([ctx + fseq], device=dev)
            o = model(input_ids=s)
            lp, v, i = topk_rows(o.logits[0, T:-1])
            tgt = torch.tensor(fseq[1:], device=dev)
            res['full'].append(dict(gen=fgen, seq=fseq, top_v=v, top_i=i, tgt_lp=lp.gather(1, tgt[:, None])[:, 0].cpu()))
            print(f'hf q{qi}: am gen {len(gen)} full gen {len(fgen)} {time.time() - t0:.0f}s', flush=True)
    res['time_s'] = time.time() - t0
    torch.save(res, a.out)


def stage_vllm(a):
    os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
    if a.mode not in ('full_flash', 'am_aug', 'am_aug_zero'):
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    sys.path.insert(0, HERE)
    from am_vllm import load_am_cache, make_am_llm, swap_am_cache, compute_P
    from vllm import LLM, SamplingParams
    ck = load_am_cache(a.cache)
    hf = torch.load(a.hf, weights_only=False)
    kw = dict(dtype='bfloat16', seed=0, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              num_gpu_blocks_override=a.kv_blocks, enforce_eager=a.eager, max_logprobs=20)
    t0 = time.time()
    if a.mode in ('full', 'full_flash'):
        if ck.get('rope_scaling'):
            kw['hf_overrides'] = {'rope_scaling': ck['rope_scaling']}
        llm = LLM(model=ck['model'], enable_prefix_caching=True, **kw)
        prefix = list(ck['context_token_ids'])
        recs = hf['full']
    elif a.mode == 'swap':
        # engine created for ANOTHER cache (--cache2), used once, then swapped to --cache: tests swap_am_cache + prefix-cache reset
        P = max(compute_P(ck), compute_P(load_am_cache(a.cache2)))
        llm, P, prefix = make_am_llm(a.cache2, num_tokens=P, **kw)
        other = load_am_cache(a.cache2)
        from transformers import AutoTokenizer
        q2 = prompts_for(other, AutoTokenizer.from_pretrained(other['model']), 4)
        llm.generate([dict(prompt_token_ids=prefix + q) for q in q2], SamplingParams(temperature=0, max_tokens=8))
        swap_am_cache(llm, a.cache)
        recs = hf['am']
    elif a.mode in ('am_aug', 'am_aug_zero'):
        llm, P, prefix = make_am_llm(a.cache, zero_beta=(a.mode == 'am_aug_zero'), impl='augment', **kw)
        recs = hf['am']
    else:
        llm, P, prefix = make_am_llm(a.cache, zero_beta=(a.mode == 'am_zero'), **kw)
        recs = hf['am']
    t_init = time.time() - t0
    qids = hf['questions']
    t1 = time.time()
    outs = llm.generate([dict(prompt_token_ids=prefix + q) for q in qids], SamplingParams(temperature=0, max_tokens=a.gen))
    t_gen = time.time() - t1
    gens = [list(o.outputs[0].token_ids) for o in outs]
    t1 = time.time()
    outs = llm.generate([dict(prompt_token_ids=prefix + r['seq']) for r in recs],
                        SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=20))
    t_tf = time.time() - t1
    tf = []
    for o, r in zip(outs, recs):
        pl = o.prompt_logprobs
        rows = []
        for k in range(len(r['seq']) - 1):             # position k of seq predicts seq[k+1] -> prompt index len(prefix)+k+1
            d = pl[len(prefix) + k + 1]
            rows.append(None if d is None else {int(t): (float(x.logprob), int(x.rank)) for t, x in d.items()})
        tf.append(rows)
    import am_vllm
    beta_calls = am_vllm._STATE['calls']
    assert a.mode in ('full', 'full_flash', 'am_aug', 'am_aug_zero') or beta_calls > 0, 'patched FlexAttention forward was never called: beta was not applied'
    torch.save(dict(mode=a.mode, beta_calls=beta_calls, gens=gens, tf=tf, prefix_len=len(prefix), t_init=t_init, t_gen=t_gen, t_tf=t_tf,
                    gen_tokens=sum(len(g) for g in gens)), a.out)
    print(json.dumps(dict(mode=a.mode, beta_calls=beta_calls, prefix_len=len(prefix), t_init=round(t_init, 1), t_gen=round(t_gen, 1), t_tf=round(t_tf, 1),
                          gen_tokens=sum(len(g) for g in gens))), flush=True)


def compare_tf(hrecs, vtf, qlen):
    agg = {'question': dict(n=0, top1=0, tgt=[], topk=[]), 'continuation': dict(n=0, top1=0, tgt=[], topk=[])}
    missing = nonfinite = 0
    for r, rows, ql in zip(hrecs, vtf, qlen):
        seq = r['seq']
        for k, d in enumerate(rows):
            if d is None or not d:
                missing += 1; continue
            if not all(math.isfinite(lp) for lp, _ in d.values()):
                nonfinite += 1; continue
            part = agg['question' if k + 1 < ql else 'continuation']
            hv, hi = r['top_v'][k], r['top_i'][k].tolist()
            hmap = dict(zip(hi, hv.tolist()))
            tgt = seq[k + 1]
            vtop1 = min(d.items(), key=lambda kv: kv[1][1])[0]
            part['n'] += 1
            part['top1'] += int(vtop1 == hi[0])
            part['tgt'].append(abs(d[tgt][0] - float(r['tgt_lp'][k])))
            diffs = [abs(lp - hmap[t]) for t, (lp, rk) in d.items() if t in hmap]
            part['topk'].append(max(diffs) if diffs else float('nan'))
    out = {}
    for name, p in agg.items():
        if p['n'] == 0:
            continue
        tg, tk = torch.tensor(p['tgt']), torch.tensor(p['topk'])
        out[name] = dict(positions=p['n'], top1_agree=round(p['top1'] / p['n'], 4), target_lp_absdiff_mean=round(float(tg.mean()), 4),
                         target_lp_absdiff_max=round(float(tg.max()), 4), top20_lp_absdiff_max=round(float(tk[~tk.isnan()].max()), 4),
                         top20_lp_absdiff_median_of_max=round(float(tk.nanmedian()), 4))
    out['missing_positions'] = missing
    out['nonfinite_positions'] = nonfinite
    return out


def compare_gen(hgens, vgens, eos):
    same, pref, n = 0, [], len(hgens)
    for h, v in zip(hgens, vgens):
        h = [t for t in h]; v = list(v)
        # HF generate pads after EOS in batch mode; here batch=1 so h ends at EOS or max length. vLLM drops nothing.
        same += int(h == v)
        p = 0
        while p < min(len(h), len(v)) and h[p] == v[p]:
            p += 1
        pref.append(p)
    return dict(identical=f'{same}/{n}', common_prefix_mean=round(sum(pref) / n, 1), common_prefix_min=min(pref),
                lengths_hf=[len(h) for h in hgens], lengths_vllm=[len(v) for v in vgens])


def stage_compare(a):
    hf = torch.load(a.hf, weights_only=False)
    qlen = [len(q) for q in hf['questions']]
    rep = dict(cache=a.cache, n_questions=len(qlen))
    V = {}
    for m in ('am', 'am_zero', 'full', 'full_flash', 'swap', 'am_aug', 'am_aug_zero'):
        p = os.path.join(a.vllm_dir, f'{m}.pt')
        if os.path.exists(p):
            V[m] = torch.load(p, weights_only=False)
    if 'am' in V:
        rep['vllm_am_vs_hf_am'] = dict(teacher_forced=compare_tf(hf['am'], V['am']['tf'], qlen),
                                       greedy=compare_gen([r['gen'] for r in hf['am']], V['am']['gens'], hf['eos']))
    if 'am_zero' in V:
        rep['vllm_am_zero_beta_vs_hf_am'] = dict(teacher_forced=compare_tf(hf['am'], V['am_zero']['tf'], qlen),
                                                 greedy=compare_gen([r['gen'] for r in hf['am']], V['am_zero']['gens'], hf['eos']))
        rep['vllm_am_zero_beta_vs_hf_am_zero_beta'] = dict(teacher_forced=compare_tf(hf['am_zero'], V['am_zero']['tf'], qlen))
    if 'full' in V:
        rep['noise_floor_vllm_full_vs_hf_full'] = dict(teacher_forced=compare_tf(hf['full'], V['full']['tf'], qlen),
                                                       greedy=compare_gen([r['gen'] for r in hf['full']], V['full']['gens'], hf['eos']))
    if 'full_flash' in V:
        rep['noise_floor_vllm_full_flashattn_vs_hf_full'] = dict(teacher_forced=compare_tf(hf['full'], V['full_flash']['tf'], qlen),
                                                                 greedy=compare_gen([r['gen'] for r in hf['full']], V['full_flash']['gens'], hf['eos']))
    if 'am_aug' in V:
        rep['vllm_augment_flash_am_vs_hf_am'] = dict(teacher_forced=compare_tf(hf['am'], V['am_aug']['tf'], qlen),
                                                     greedy=compare_gen([r['gen'] for r in hf['am']], V['am_aug']['gens'], hf['eos']))
    if 'am_aug_zero' in V:
        rep['vllm_augment_flash_zero_beta_vs_hf_am'] = dict(teacher_forced=compare_tf(hf['am'], V['am_aug_zero']['tf'], qlen),
                                                            greedy=compare_gen([r['gen'] for r in hf['am']], V['am_aug_zero']['gens'], hf['eos']))
        rep['vllm_augment_flash_zero_beta_vs_hf_am_zero_beta'] = dict(teacher_forced=compare_tf(hf['am_zero'], V['am_aug_zero']['tf'], qlen))
    if 'swap' in V:
        rep['vllm_swapped_engine_am_vs_hf_am'] = dict(teacher_forced=compare_tf(hf['am'], V['swap']['tf'], qlen),
                                                      greedy=compare_gen([r['gen'] for r in hf['am']], V['swap']['gens'], hf['eos']),
                                                      engine_P=V['swap']['prefix_len'])
    # HF itself: beta vs zero-beta on the same tokens (how much beta matters in the reference implementation)
    d = [float((r1['tgt_lp'] - r0['tgt_lp']).abs().max()) for r1, r0 in zip(hf['am'], hf['am_zero'])]
    rep['hf_am_vs_hf_am_zero_beta_target_lp_absdiff_max'] = round(max(d), 4)
    rep['timing'] = {m: dict(init_s=round(v['t_init'], 1), greedy_s=round(v['t_gen'], 1), greedy_tokens=v['gen_tokens'],
                             prefix_len=v['prefix_len']) for m, v in V.items()}
    rep['hf_time_s'] = round(hf['time_s'], 1)
    json.dump(rep, open(a.out, 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['hf', 'vllm', 'compare'])
    ap.add_argument('--cache', help='cache file (required for hf/vllm; only a label in the compare report)')
    ap.add_argument('--hf')
    ap.add_argument('--cache2', help='swap mode: the cache the engine is created with before swapping to --cache')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', default='am', choices=['am', 'am_zero', 'full', 'full_flash', 'swap', 'am_aug', 'am_aug_zero'])
    ap.add_argument('--vllm-dir')
    ap.add_argument('--n', type=int, default=16)
    ap.add_argument('--gen', type=int, default=256)
    ap.add_argument('--tf', type=int, default=64)
    ap.add_argument('--max-model-len', type=int, default=16384)
    ap.add_argument('--gpu-mem', type=float, default=0.6)
    ap.add_argument('--kv-blocks', type=int, default=8192)
    ap.add_argument('--eager', action='store_true')
    a = ap.parse_args()
    a.cache = os.path.abspath(a.cache); a.out = os.path.abspath(a.out)
    if a.cache2: a.cache2 = os.path.abspath(a.cache2)
    if a.hf: a.hf = os.path.abspath(a.hf)
    if a.vllm_dir: a.vllm_dir = os.path.abspath(a.vllm_dir)
    if a.stage != 'compare' and not a.cache: ap.error('--cache is required for the hf and vllm stages')
    dict(hf=stage_hf, vllm=stage_vllm, compare=stage_compare)[a.stage](a)
