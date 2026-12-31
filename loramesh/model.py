"""
A from-scratch, Llama-architecture decoder (also covers Mistral) written so every
piece of math is visible. It loads standard Hugging Face checkpoints because its
parameter names match the HF `LlamaForCausalLM` layout exactly.

Guide: docs/01-transformer-and-lora-math.md

Shapes used throughout:
    B  = batch rows (sequences being processed together)
    T  = tokens per row in this forward call (prompt length at prefill, 1 at decode)
    D  = hidden size                 H  = query heads
    Hk = key/value heads (GQA)       hd = head dim = D / H
    S  = number of KV-cache slots    M  = max sequence length per slot
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- config
@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: Optional[int] = None
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: Optional[dict] = None
    max_position_embeddings: int = 8192
    tie_word_embeddings: bool = False
    bos_token_id: Optional[int] = 1
    eos_token_id: list = field(default_factory=lambda: [2])

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if isinstance(self.eos_token_id, int):
            self.eos_token_id = [self.eos_token_id]
        if self.eos_token_id is None:
            self.eos_token_id = []

    @classmethod
    def from_hf_dict(cls, d: dict) -> "ModelConfig":
        names = set(cls.__dataclass_fields__)
        kw = {k: v for k, v in d.items() if k in names}
        # HF uses "rope_parameters" in newer versions and "rope_scaling" in older ones
        rp = d.get("rope_parameters") or {}
        if "rope_theta" not in kw and "rope_theta" in rp:
            kw["rope_theta"] = rp["rope_theta"]
        if kw.get("rope_scaling") is None and rp.get("rope_type") not in (None, "default"):
            kw["rope_scaling"] = rp
        return cls(**kw)

    @classmethod
    def from_json(cls, path: str) -> "ModelConfig":
        with open(path) as f:
            return cls.from_hf_dict(json.load(f))


# --------------------------------------------------------------------------- RMSNorm
class RMSNorm(nn.Module):
    """y = x / sqrt(mean(x^2) + eps) * g   (no mean subtraction, no bias, unlike LayerNorm)."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()  # do the reduction in fp32 for numerical stability
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


# --------------------------------------------------------------------------- RoPE
def rope_inv_freq(cfg: ModelConfig) -> torch.Tensor:
    """theta_i = base^(-2i/hd) for i in [0, hd/2). Optionally Llama-3.1 frequency scaling."""
    hd = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    rs = cfg.rope_scaling or {}
    if rs.get("rope_type", rs.get("type")) == "llama3":
        factor = rs["factor"]
        lo, hi = rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0)
        old_ctx = rs["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv_freq
        lo_wl, hi_wl = old_ctx / lo, old_ctx / hi
        scaled = torch.where(wavelen > lo_wl, inv_freq / factor, inv_freq)
        smooth = (old_ctx / wavelen - lo) / (hi - lo)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= hi_wl) & (wavelen <= lo_wl)
        inv_freq = torch.where(medium, smoothed, scaled)
    return inv_freq.float()


def rope_cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor, dtype):
    """positions [B,T] -> cos, sin [B,1,T,hd] (HF 'rotate_half' layout: freqs duplicated)."""
    freqs = positions[..., None].float() * inv_freq[None, None, :]  # [B,T,hd/2]
    emb = torch.cat([freqs, freqs], dim=-1)  # [B,T,hd]
    return emb.cos().to(dtype)[:, None], emb.sin().to(dtype)[:, None]


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    # Pairs (x_j, x_{j+hd/2}) are rotated by angle pos*theta_j:
    # [x1', x2'] = [x1 cos - x2 sin, x2 cos + x1 sin]
    return x * cos + rotate_half(x) * sin


# --------------------------------------------------------------------------- KV cache
class KVCache:
    """
    Slot-based static KV cache. Each in-flight sequence owns one slot; a slot holds
    up to M positions of keys and values for every layer.

        k[layer], v[layer] : [S, Hk, M, hd]

    Memory = 2 (k,v) * L * S * Hk * M * hd * bytes_per_elem.
    """

    def __init__(self, cfg: ModelConfig, num_slots: int, max_seq: int, device, dtype):
        shape = (num_slots, cfg.num_key_value_heads, max_seq, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.num_hidden_layers)]
        self.num_slots, self.max_seq = num_slots, max_seq

    @staticmethod
    def bytes_needed(cfg: ModelConfig, num_slots: int, max_seq: int, bytes_per_elem: int) -> int:
        return 2 * cfg.num_hidden_layers * num_slots * cfg.num_key_value_heads * max_seq * cfg.head_dim * bytes_per_elem


@dataclass
class ForwardBatch:
    """Everything a forward pass needs to know besides the token ids."""
    positions: torch.Tensor          # [B,T] absolute position of every token
    slots: torch.Tensor              # [B]   KV-cache slot owned by each row
    is_prefill: bool                 # prefill: T>=1 fresh tokens starting at pos 0; decode: T==1
    cache: KVCache
    kv_len: int = 0                  # decode only: attend over cache[:, :, :kv_len]


# --------------------------------------------------------------------------- attention
class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.cfg, self.layer_idx = cfg, layer_idx
        H, Hk, hd, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.k_proj = nn.Linear(D, Hk * hd, bias=False)
        self.v_proj = nn.Linear(D, Hk * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

    def forward(self, x, cos, sin, fb: ForwardBatch):
        B, T, _ = x.shape
        H, Hk, hd = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        q = self.q_proj(x).view(B, T, H, hd).transpose(1, 2)    # [B,H,T,hd]
        k = self.k_proj(x).view(B, T, Hk, hd).transpose(1, 2)   # [B,Hk,T,hd]
        v = self.v_proj(x).view(B, T, Hk, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        kc, vc = fb.cache.k[self.layer_idx], fb.cache.v[self.layer_idx]
        if fb.is_prefill:
            # Write the prompt's K/V into each row's slot at positions [0, T).
            kc[fb.slots, :, :T] = k
            vc[fb.slots, :, :T] = v
            # Fresh prompt: plain causal attention over the T new tokens.
            # With no explicit mask, SDPA can dispatch to the FlashAttention kernel on GPU.
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(H != Hk))
        else:
            # Decode: each row writes ONE new K/V at its own position (rows differ in length).
            pos = fb.positions[:, 0]                              # [B]
            kc[fb.slots, :, pos] = k[:, :, 0]                     # advanced indexing -> [B,Hk,hd]
            vc[fb.slots, :, pos] = v[:, :, 0]
            L = fb.kv_len
            keys, vals = kc[fb.slots, :, :L], vc[fb.slots, :, :L]  # [B,Hk,L,hd]
            # Row b may only see cache positions <= pos[b] (the rest is stale/empty).
            mask = torch.arange(L, device=x.device)[None, :] <= pos[:, None]   # [B,L]
            out = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask[:, None, None, :],
                                                 enable_gqa=(H != Hk))
        out = out.transpose(1, 2).reshape(B, T, H * hd)
        return self.o_proj(out)


# --------------------------------------------------------------------------- MLP
class MLP(nn.Module):
    """SwiGLU: down( silu(gate(x)) * up(x) )."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D, I = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x, cos, sin, fb):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, fb)   # pre-norm residual
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class _Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class LlamaForCausalLM(nn.Module):
    """Parameter names match HF: model.embed_tokens, model.layers.N.self_attn.q_proj, ..., lm_head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = _Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.register_buffer("inv_freq", rope_inv_freq(cfg), persistent=False)

    def init_buffers(self, device):
        """Non-persistent buffers are not in checkpoints; rebuild them after meta-device init."""
        self.inv_freq = rope_inv_freq(self.cfg).to(device)

    def forward(self, input_ids: torch.Tensor, fb: ForwardBatch, last_only: bool = True):
        x = self.model.embed_tokens(input_ids)
        cos, sin = rope_cos_sin(self.inv_freq, fb.positions, x.dtype)
        for layer in self.model.layers:
            x = layer(x, cos, sin, fb)
        x = self.model.norm(x)
        if last_only:  # serving only needs the next-token distribution
            x = x[:, -1:]
        return self.lm_head(x).float()   # logits [B, T or 1, V]
