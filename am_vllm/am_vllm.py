"""Serve an Attention Matching (AM) compacted KV cache in vLLM 0.11 (V1 engine), 2026-12-22.

AM (Zweiger et al. 2026, arXiv 2602.16284) replaces the KV cache of a context of T tokens by, per layer and KV head, a smaller set of
keys C_k (a subset of the original post-RoPE keys, each keeping its ORIGINAL RoPE rotation), refit values C_v and a per-key scalar
bias beta that is added to the attention logit: softmax_j(q.k_j * scale + beta_j). In the authors' HF generation
(attention-matching/models/cache.py, CompactedPrefixCache) the tokens that follow the compacted prefix get RoPE positions T, T+1, ...

How this module reproduces that inside vLLM
1. Placement. Every prompt is [P placeholder tokens] + [question tokens]. P = the longest compacted layer length, rounded up to a
   multiple of the vLLM block size. A KV connector (AMCompactedConnector) reports the P
   placeholder tokens as an external cache hit and writes the compacted keys/values into their KV blocks before the forward pass.
   Shorter heads/layers are padded with zero keys/values whose beta = -inf (the authors pad heads inside a layer the same way).
2. Positions. vLLM prefills the question from physical position P. Only relative positions matter for RoPE, so every stored key is
   re-rotated by RoPE(P - T) (pure rotation, the YaRN attention factor already in the key is left untouched). Then
   q(P + j) . k' = q(T + j) . k for every key: the same relative offsets as the authors' setup. The rotation uses the inverse
   frequencies of the HF config that produced the cache (rope_theta and rope_scaling, e.g. YaRN), recomputed in float64.
3. beta. FlashAttention has no additive bias, so the engine must run with the FlexAttention backend
   (VLLM_ATTENTION_BACKEND=FLEX_ATTENTION). FlexAttentionImpl.forward is monkeypatched (class attribute, nothing edited on disk) to
   pass a per-layer score_mod that adds beta[layer][kv_head = q_head // group, logical_kv_index] for logical kv index < P and 0 for
   the question/generated tokens. Physical->logical kv index conversion uses the same block-table inverse as the backend itself.

Assumptions (checked at load time): one compacted cache per engine, every request starts with the P placeholder tokens, standard
(non-MLA, non-sliding) attention with KV layout [2, num_blocks, block_size, num_kv_heads, head_size], single GPU. The default
rounds beta to bfloat16 because the authors' HF generation casts beta to the model dtype (models/generate.py).

Use make_am_llm() below, or see README.md.
"""
from dataclasses import dataclass, field
import math
import os
import re

import torch

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole
from vllm.logger import init_logger

logger = init_logger(__name__)

FORMAT = 'am_compacted_kv/v1'


# ----------------------------------------------------------------------------------------------------------------------------
# cache preparation (pure torch, also usable on CPU)
# ----------------------------------------------------------------------------------------------------------------------------
def load_am_cache(path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck.get('format') == FORMAT, f'{path}: not an {FORMAT} file (format={ck.get("format")})'
    return ck


def rope_inv_freq(hf_config):
    """HF inverse frequencies (float32, as HF computes them) for this config, including rope_scaling (YaRN etc.)."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    rs = getattr(hf_config, 'rope_scaling', None) or {}
    rope_type = rs.get('rope_type', rs.get('type', 'default')) or 'default'
    inv_freq, _attention_factor = ROPE_INIT_FUNCTIONS[rope_type](hf_config, 'cpu')
    return inv_freq.float()


def rerotate(keys, delta, inv_freq):
    """Apply the pure RoPE rotation R(delta) (rotate_half / neox convention, as Qwen3/Llama) to keys [..., D] in float64."""
    freqs = float(delta) * inv_freq.double()                                    # [D/2]
    emb = torch.cat([freqs, freqs])                                             # [D]
    cos, sin = emb.cos(), emb.sin()
    k = keys.double()
    h = k.shape[-1] // 2
    rot = torch.cat([-k[..., h:], k[..., :h]], -1)
    return k * cos + rot * sin


def hf_config_for_cache(ck, model=None):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model or ck['model'])
    cfg.rope_scaling = ck.get('rope_scaling')
    return cfg


def compute_P(ck, block_size=16):
    tmax = max(int(k.shape[-2]) for k in ck['keys'])
    return max(block_size, int(math.ceil(tmax / block_size)) * block_size)


PAD_LOGIT = -1.0e4      # augmented layout: logit bias of padding slots (exp(-1e4) = 0 exactly in fp32; -inf would give 0*inf)


def prepare_prefix(ck, hf_config, P, beta_dtype='bfloat16', zero_beta=False, kv_dtype=torch.bfloat16, rotate=True,
                   augment_dim=None, scale=None):
    """Return (kv, beta): kv = list over layers of [2, P, KVH*D] (kv_dtype), beta = [L, KVH, P] float32 (-inf on padding).

    zero_beta: set beta = 0 on every real (finite-beta) key, keep -inf on padding (ablation: AM without the bias term).
    rotate=False skips the RoPE(P - T) re-rotation (only for debugging).
    augment_dim (impl='augment'): keys/values are widened to augment_dim channels; key channel D holds beta/scale (padding:
    PAD_LOGIT/scale) and the patched attention gives every query a 1 in channel D, so scale*q'.k' = scale*q.k + beta."""
    T = int(ck['original_seq_len'])
    inv_freq = rope_inv_freq(hf_config)
    kv, betas = [], []
    for k, v, b in zip(ck['keys'], ck['values'], ck['beta']):
        k, v, b = k.squeeze(0), v.squeeze(0), b.squeeze(0)                      # [KVH, t, D], [KVH, t, D], [KVH, t]
        kvh, t, d = k.shape
        assert t <= P, (t, P)
        k2 = rerotate(k, P - T, inv_freq) if rotate else k.double()
        b = b.float()
        if beta_dtype == 'bfloat16':
            b = b.to(torch.bfloat16).float()
        if zero_beta:
            b = torch.where(torch.isfinite(b), torch.zeros_like(b), b)
        bp = torch.full((kvh, P), float('-inf')); bp[:, :t] = b
        dd = augment_dim or d
        kp = torch.zeros(kvh, P, dd, dtype=torch.float64); kp[:, :t, :d] = k2
        vp = torch.zeros(kvh, P, dd, dtype=torch.float64); vp[:, :t, :d] = v.double()
        if augment_dim:
            assert augment_dim > d and scale is not None
            kp[:, :, d] = torch.where(torch.isfinite(bp), bp, torch.full_like(bp, PAD_LOGIT)).double() / scale
        kv.append(torch.stack([kp.permute(1, 0, 2).reshape(P, kvh * dd), vp.permute(1, 0, 2).reshape(P, kvh * dd)]).to(kv_dtype))
        betas.append(bp)
    return kv, torch.stack(betas)


# ----------------------------------------------------------------------------------------------------------------------------
# FlexAttention score_mod patch (worker side)
# ----------------------------------------------------------------------------------------------------------------------------
_STATE = {'beta': None, 'beta_dev': None, 'P': 0, 'calls': 0}   # calls: number of attention calls that added beta
_LAYER_RE = re.compile(r'layers\.(\d+)\.')


def _install_flex_patch():
    from vllm.v1.attention.backends import flex_attention as fa
    if getattr(fa.FlexAttentionImpl, '_am_patched', False):
        return
    orig_forward = fa.FlexAttentionImpl.forward
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    torch._dynamo.config.accumulated_cache_size_limit = max(torch._dynamo.config.accumulated_cache_size_limit, 1024)

    def am_forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None, output_block_scale=None):
        beta_cpu = _STATE['beta']
        if attn_metadata is None or beta_cpu is None or not attn_metadata.causal:
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
        m = _LAYER_RE.search(getattr(layer, 'layer_name', ''))
        assert m is not None, f'cannot parse layer index from {getattr(layer, "layer_name", None)}'
        if _STATE['beta_dev'] is None or _STATE['beta_dev'][0].device != query.device:
            _STATE['beta_dev'] = [b.to(query.device).contiguous() for b in beta_cpu]   # one [KVH, P] fp32 tensor per layer
        beta_l = _STATE['beta_dev'][int(m.group(1))]
        _STATE['calls'] += 1
        P, G, bs = _STATE['P'], self.num_queries_per_kv, attn_metadata.block_size
        assert beta_l.shape[0] == self.num_kv_heads, (beta_l.shape, self.num_kv_heads)
        p2l, lookup = attn_metadata.physical_to_logical, attn_metadata.doc_ids

        def am_score_mod(score, b, h, q_idx, kv_idx):
            # physical kv slot -> logical position inside the request (same arithmetic as FlexAttentionMetadata)
            lb = p2l[lookup[q_idx], kv_idx // bs]
            lkv = lb * bs + kv_idx % bs
            in_prefix = (lb >= 0) & (lkv < P)
            bias = beta_l[h // G, torch.clamp(lkv, 0, P - 1)]
            return score + torch.where(in_prefix, bias, torch.zeros_like(bias))

        saved = attn_metadata.transformed_score_mod
        assert saved is None, 'a score_mod is already set by vLLM; refusing to overwrite it'
        attn_metadata.transformed_score_mod = am_score_mod
        try:
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)
        finally:
            attn_metadata.transformed_score_mod = saved

    fa.FlexAttentionImpl.forward = am_forward
    fa.FlexAttentionImpl._am_patched = True
    # 2026-12-23: on A100 (164 KB shared memory per block) the score_mod kernel with the default BLOCK_M/N=64 and num_stages needs 197 KB
    # ('No valid triton configs ... out of resource'). Same fix as the Cartridges repo (CARTRIDGES_FLEX_KERNEL num_stages=1); smaller blocks
    # via AM_FLEX_BLOCK (default 32). Kernel tiling only; the attention values are unchanged.
    orig_opts = fa.get_kernel_options
    def am_kernel_options(query, block_m, block_n, use_direct_build):
        o = orig_opts(query, block_m, block_n, use_direct_build)
        if not use_direct_build:
            b = int(os.environ.get('AM_FLEX_BLOCK', 32)); o['BLOCK_M'] = min(o['BLOCK_M'], b); o['BLOCK_N'] = min(o['BLOCK_N'], b)
        o['num_stages'] = int(os.environ.get('AM_FLEX_STAGES', 1))
        return o
    fa.get_kernel_options = am_kernel_options


def _install_augment_patch(daug):
    """impl='augment' (FlashAttention, exact beta): widen Qwen3 attention to daug channels. q' = [q, 1, 0...], k' = [k, 0, 0...],
    v' = [v, 0...] for every computed token; the softmax scale stays head_dim**-0.5, and the output keeps the first head_dim
    channels. With the stored prefix keys carrying beta/scale in channel head_dim this adds exactly beta to the prefix logits and
    0 to all other logits. Must run before the model is built (the connector's worker __init__ runs before load_model)."""
    import vllm.model_executor.models.qwen3 as q3
    if getattr(q3.Qwen3Attention, '_am_daug', None) is not None:
        assert q3.Qwen3Attention._am_daug == daug, (q3.Qwen3Attention._am_daug, daug)
        return
    orig_init, orig_attention = q3.Qwen3Attention.__init__, q3.Attention

    def init(self, *args, **kwargs):
        def attention_factory(num_heads, head_size, scale, *a, **kw):
            return orig_attention(num_heads, daug, scale, *a, **kw)   # scale = original head_dim**-0.5, passed explicitly
        q3.Attention = attention_factory
        try:
            orig_init(self, *args, **kwargs)
        finally:
            q3.Attention = orig_attention

    def forward(self, positions, hidden_states):
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        d, n = self.head_dim, q.shape[0]
        q = self.q_norm(q.view(n, self.num_heads, d)).view(n, self.q_size)
        k = self.k_norm(k.view(n, self.num_kv_heads, d)).view(n, self.kv_size)
        q, k = self.rotary_emb(positions, q, k)
        q = q.view(n, self.num_heads, d); k = k.view(n, self.num_kv_heads, d); v = v.reshape(n, self.num_kv_heads, d)
        q = torch.cat([q, q.new_ones(n, self.num_heads, 1), q.new_zeros(n, self.num_heads, daug - d - 1)], -1)
        k = torch.cat([k, k.new_zeros(n, self.num_kv_heads, daug - d)], -1)
        v = torch.cat([v, v.new_zeros(n, self.num_kv_heads, daug - d)], -1)
        o = self.attn(q.view(n, self.num_heads * daug), k.view(n, self.num_kv_heads * daug), v.view(n, self.num_kv_heads * daug))
        o = o.view(n, self.num_heads, daug)[..., :d].reshape(n, self.num_heads * d)
        output, _ = self.o_proj(o)
        return output

    q3.Qwen3Attention.__init__ = init
    q3.Qwen3Attention.forward = forward
    q3.Qwen3Attention._am_daug = daug
    # FA3 ahead-of-time scheduling metadata is computed with model_config.get_head_size() (= 128): use the real head size
    from vllm.v1.attention.backends import flash_attn as fa
    if not getattr(fa.FlashAttentionMetadataBuilder, '_am_daug', None):
        orig_b = fa.FlashAttentionMetadataBuilder.__init__

        def binit(self, *a, **kw):
            orig_b(self, *a, **kw)
            self.headdim = daug
        fa.FlashAttentionMetadataBuilder.__init__ = binit
        fa.FlashAttentionMetadataBuilder._am_daug = daug


def _install_logprobs_patch():
    """Prompt log-probs: vLLM allocates the per-request buffer with torch.empty and fills rows from num_computed_tokens on.
    Rows for tokens that were never computed in this engine (our P externally written placeholder tokens) stay uninitialized,
    and detokenizing their random token ids raised 'OverflowError: out of range integral type conversion' (validation job 1860).
    Initialize the buffer instead: token id 0, logprob NaN, rank -1 for those rows (they carry no information). Rows that vLLM
    computes are overwritten exactly as before."""
    from vllm.v1 import outputs as vo
    if getattr(vo.LogprobsTensors, '_am_patched', False):
        return

    def empty_cpu(num_positions, num_tokens_per_position):
        return vo.LogprobsTensors(
            logprob_token_ids=torch.zeros((num_positions, num_tokens_per_position), dtype=torch.int32, device='cpu'),
            logprobs=torch.full((num_positions, num_tokens_per_position), float('nan'), dtype=torch.float32, device='cpu'),
            selected_token_ranks=torch.full((num_positions,), -1, dtype=torch.int32, device='cpu'))
    vo.LogprobsTensors.empty_cpu = staticmethod(empty_cpu)
    vo.LogprobsTensors._am_patched = True


_install_logprobs_patch()


# ----------------------------------------------------------------------------------------------------------------------------
# KV connector
# ----------------------------------------------------------------------------------------------------------------------------
@dataclass
class AMMeta(KVConnectorMetadata):
    slot_mappings: list = field(default_factory=list)      # one LongTensor [P] per request that needs the prefix written


class AMCompactedConnector(KVConnectorBase_V1):
    """kv_connector_extra_config: am_cache_path (.pt from am_export.py), num_tokens (= P), optional zero_beta (bool),
    beta_dtype ('bfloat16' default | 'float32')."""

    def __init__(self, vllm_config, role):
        super().__init__(vllm_config=vllm_config, role=role)
        cfg = vllm_config.kv_transfer_config
        self.path = cfg.get_from_extra_config('am_cache_path', None)
        self.P = int(cfg.get_from_extra_config('num_tokens', 0))
        self.block_size = vllm_config.cache_config.block_size
        assert self.path and self.P > 0 and self.P % self.block_size == 0, (self.path, self.P, self.block_size)
        self._need_load = {}
        self._kv = None
        self.impl = cfg.get_from_extra_config('impl', 'flex')
        self.daug = int(cfg.get_from_extra_config('augment_dim', 160))
        assert self.impl in ('flex', 'augment'), self.impl
        if role == KVConnectorRole.WORKER:
            backend = os.environ.get('VLLM_ATTENTION_BACKEND', '')
            if self.impl == 'flex':
                assert backend == 'FLEX_ATTENTION', ('impl=flex needs VLLM_ATTENTION_BACKEND=FLEX_ATTENTION before creating the '
                                                     f'engine (got {backend!r})')
            else:
                assert backend in ('', 'FLASH_ATTN'), f'impl=augment is validated with FlashAttention only (got {backend!r})'
                hf = vllm_config.model_config.hf_config
                assert 'Qwen3ForCausalLM' in (hf.architectures or []), 'impl=augment patches Qwen3Attention only'
                _install_augment_patch(self.daug)
            self._vllm_config = vllm_config
            self.load_cache(self.path, bool(cfg.get_from_extra_config('zero_beta', False)),
                            cfg.get_from_extra_config('beta_dtype', 'bfloat16'))

    def load_cache(self, path, zero_beta=False, beta_dtype='bfloat16'):
        """Worker side: (re)load an AM cache into this connector and the score_mod state. Its padded length must fit in P."""
        vllm_config = self._vllm_config
        ck = load_am_cache(path)
        hf = vllm_config.model_config.hf_config
        # the cache must have been made with the same RoPE as the engine uses for the queries
        eng_rs, ck_rs = getattr(hf, 'rope_scaling', None) or {}, ck.get('rope_scaling') or {}
        same = all(eng_rs.get(k) == v for k, v in ck_rs.items()) and (bool(ck_rs) == bool(eng_rs) or
                                                                      eng_rs.get('rope_type', 'default') == 'default')
        assert same, (f'rope_scaling mismatch: engine {eng_rs} vs cache {ck_rs}; '
                      'pass hf_overrides={"rope_scaling": cache["rope_scaling"]} (make_am_llm does this)')
        assert float(hf.rope_theta) == float(ck['rope_theta']), (hf.rope_theta, ck['rope_theta'])
        assert compute_P(ck, self.block_size) <= self.P, (f'cache {path} needs P={compute_P(ck, self.block_size)} > engine '
                                                          f'P={self.P}; create the engine with num_tokens >= the largest cache')
        zero = bool(zero_beta)
        hcfg = hf_config_for_cache(ck, vllm_config.model_config.model)
        aug = self.impl == 'augment'
        self._kv_cpu, beta = prepare_prefix(ck, hcfg, self.P, beta_dtype=beta_dtype, zero_beta=zero,
                                            augment_dim=self.daug if aug else None,
                                            scale=hcfg.head_dim ** -0.5 if aug else None)
        self._kv = None
        self.path = path
        if aug:
            _STATE['calls'] = -1          # marker: beta lives in the keys, no score_mod
        else:
            _STATE['beta'] = list(beta.unbind(0)); _STATE['beta_dev'] = None; _STATE['P'] = self.P
            _install_flex_patch()
        logger.info('AM cache %s: %d layers, T=%d, P=%d, zero_beta=%s', path, len(self._kv_cpu), ck['original_seq_len'], self.P, zero)

    # ---------------- scheduler side ----------------
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if num_computed_tokens >= self.P or len(request.prompt_token_ids) <= self.P:
            return 0, False
        return self.P - num_computed_tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        if num_external_tokens > 0:
            self._need_load[request.request_id] = num_external_tokens

    def build_connector_meta(self, scheduler_output):
        meta = AMMeta()
        for req in scheduler_output.scheduled_new_reqs:
            if req.req_id in self._need_load:
                block_ids = torch.tensor(req.block_ids[0][: self.P // self.block_size])
                slots = (block_ids.view(-1, 1) * self.block_size + torch.arange(self.block_size).view(1, -1)).flatten()
                meta.slot_mappings.append(slots)
        self._need_load.clear()
        return meta

    # ---------------- worker side ----------------
    def start_load_kv(self, forward_context, **kwargs):
        meta = self._get_connector_metadata()
        if not isinstance(meta, AMMeta) or not meta.slot_mappings:
            return
        for name, layer in forward_context.no_compile_layers.items():
            cache = getattr(layer, 'kv_cache', None)
            if cache is None:
                continue
            m = _LAYER_RE.search(name)
            if m is None:
                continue
            dst = cache[forward_context.virtual_engine]                    # [2, num_blocks, block_size, kvh, hd]
            assert dst.dim() == 5 and dst.shape[0] == 2, dst.shape
            assert dst.shape[3] * dst.shape[4] == self._kv_cpu[0].shape[-1], (dst.shape, self._kv_cpu[0].shape)
            if self._kv is None:
                self._kv = [x.to(dst.device) for x in self._kv_cpu]
            src = self._kv[int(m.group(1))].to(dst.dtype)
            flat = dst.view(2, dst.shape[1] * dst.shape[2], -1)
            for slots in meta.slot_mappings:
                flat[:, slots.to(dst.device), :] = src

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return

    def wait_for_save(self):
        return


# ----------------------------------------------------------------------------------------------------------------------------
# convenience
# ----------------------------------------------------------------------------------------------------------------------------
def make_am_llm(cache_path, model=None, zero_beta=False, beta_dtype='bfloat16', block_size=16, num_tokens=None, impl='augment',
                augment_dim=160, **llm_kwargs):
    """Create a vLLM LLM serving this AM cache. Returns (llm, P, placeholder_ids).

    Build every prompt as placeholder_ids + question_token_ids (question = the text that followed the compacted context, e.g. the
    authors' format_question(...) output). Do not mix requests without the prefix into this engine.
    num_tokens: optional larger P (multiple of block_size) so that later swap_am_cache() calls can load bigger caches.
    impl: 'flex' (FlexAttention + score_mod adding beta) or 'augment' (FlashAttention; beta stored in an extra key channel,
    heads widened to augment_dim channels; Qwen3 only)."""
    import sys
    if impl == 'flex':
        os.environ['VLLM_ATTENTION_BACKEND'] = 'FLEX_ATTENTION'
    else:
        assert os.environ.get('VLLM_ATTENTION_BACKEND', '') in ('', 'FLASH_ATTN'), os.environ.get('VLLM_ATTENTION_BACKEND')
        _install_augment_patch(augment_dim)    # in-process engine (VLLM_ENABLE_V1_MULTIPROCESSING=0); the worker installs it too
        # vLLM's torch.compile cache key does not see this patch: never load (or store) compiled graphs of the unpatched model
        os.environ['VLLM_DISABLE_COMPILE_CACHE'] = '1'
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path:
        sys.path.insert(0, d)
    from vllm import LLM
    from vllm.config import KVTransferConfig
    from transformers import AutoTokenizer
    ck = load_am_cache(cache_path)
    model = model or ck['model']
    P = compute_P(ck, block_size)
    if num_tokens is not None:
        assert num_tokens >= P and num_tokens % block_size == 0, (num_tokens, P, block_size)
        P = int(num_tokens)
    if ck.get('rope_scaling'):
        hf_over = dict(llm_kwargs.pop('hf_overrides', {}) or {}); hf_over['rope_scaling'] = ck['rope_scaling']
        llm_kwargs['hf_overrides'] = hf_over
    llm_kwargs.setdefault('enable_prefix_caching', True)
    kv = KVTransferConfig(kv_connector='AMCompactedConnector', kv_connector_module_path='am_vllm', kv_role='kv_both',
                          kv_connector_extra_config=dict(am_cache_path=os.path.abspath(cache_path), num_tokens=P,
                                                         zero_beta=bool(zero_beta), beta_dtype=beta_dtype, impl=impl,
                                                         augment_dim=int(augment_dim)))
    llm_kwargs.setdefault('disable_cascade_attn', __import__('os').environ.get('VLLM_CASCADE') != '1')  # vLLM 0.10.2/0.11.0 cascade attention (shared prefix >= 256 tokens) produced repetition loops in long sampled outputs; disabled unless VLLM_CASCADE=1 (see README)
    llm = LLM(model=model, block_size=block_size, kv_transfer_config=kv, **llm_kwargs)
    tok = AutoTokenizer.from_pretrained(model)
    ph = tok.pad_token_id if tok.pad_token_id is not None else 0
    return llm, P, [ph] * P


def swap_am_cache(llm, cache_path, zero_beta=False, beta_dtype='bfloat16'):
    """Replace the AM cache served by an existing engine (same model and RoPE config; padded length <= the engine's P).

    Needs the engine core in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0) and no requests in flight. Resets vLLM's prefix
    cache so that the placeholder blocks are written again with the new cache on the next request. Avoids one engine start-up per
    context (e.g. one QuALITY article after another)."""
    from vllm.distributed.kv_transfer.kv_transfer_state import get_kv_transfer_group, has_kv_transfer_group
    assert has_kv_transfer_group(), 'no worker-side KV connector in this process: set VLLM_ENABLE_V1_MULTIPROCESSING=0'
    conn = get_kv_transfer_group()
    assert isinstance(conn, AMCompactedConnector), type(conn)
    conn.load_cache(os.path.abspath(cache_path), zero_beta=zero_beta, beta_dtype=beta_dtype)
    # LLM.reset_prefix_cache() returns None in vLLM 0.11 (V1), so call the in-process scheduler, which returns success
    sched = getattr(getattr(getattr(llm.llm_engine, 'engine_core', None), 'engine_core', None), 'scheduler', None)
    assert sched is not None, 'engine core not in this process: set VLLM_ENABLE_V1_MULTIPROCESSING=0 before creating the LLM'
    ok = sched.reset_prefix_cache()
    assert ok, 'prefix-cache reset refused: some KV blocks are still in use (requests in flight?)'
    cached = sched.kv_cache_manager.block_pool.cached_block_hash_to_block
    assert len(getattr(cached, '_cache', cached)) == 0, 'prefix cache still holds block hashes after reset'
