"""
Loads a Hugging Face Llama/Mistral checkpoint (local dir or Hub id) into our model,
optionally quantizes the base projections, then injects the multi-LoRA slots.

Order matters:  meta-device skeleton -> real weights (assign) -> quantize -> inject LoRA
Guides: docs/01-transformer-and-lora-math.md, docs/02-quantization-and-gpu-kernels.md
"""
from __future__ import annotations

import glob
import json
import logging
import os
from typing import Optional

import torch

from .lora import DEFAULT_TARGETS, inject_multi_lora
from .model import LlamaForCausalLM, ModelConfig
from .quant import quantize_linear

log = logging.getLogger("loramesh.loader")

QUANT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pick_device_dtype(device: Optional[str] = None, dtype: Optional[str] = None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if dtype:
        return dev, getattr(torch, dtype)
    if dev.type == "cuda":
        major, _ = torch.cuda.get_device_capability(dev)
        # Ampere (8.x: A10G, A100, L4=8.9) has native bf16; Turing T4 (7.5) does not -> fp16.
        return dev, (torch.bfloat16 if major >= 8 else torch.float16)
    return dev, torch.float32


def resolve_model_dir(model: str) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download  # needs HF_TOKEN for gated models (Llama)

    return snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])


def _iter_tensors(model_dir: str):
    """Yield (name, cpu_tensor) one at a time, so peak host RAM ≈ the largest single tensor
    (≈1 GiB for Llama-3 embeddings) instead of the whole checkpoint (15 GiB for 8B).
    That matters under WSL2, which by default only gets half of the machine's RAM."""
    from safetensors import safe_open

    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors in {model_dir}")
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as fh:
            for k in fh.keys():
                yield k, fh.get_tensor(k)


def _set_param(m, key: str, t: torch.Tensor):
    mod_name, _, p_name = key.rpartition(".")
    mod = m.get_submodule(mod_name)
    mod._parameters[p_name] = torch.nn.Parameter(t, requires_grad=False)


def load_model(model: str, device=None, dtype=None, quantization: Optional[str] = None,
               lora_slots: int = 4, lora_max_rank: int = 16, lora_targets=DEFAULT_TARGETS):
    dev, dt = pick_device_dtype(device, dtype)
    model_dir = resolve_model_dir(model)
    cfg = ModelConfig.from_json(os.path.join(model_dir, "config.json"))

    # 1) Build the module tree without allocating memory.
    with torch.device("meta"):
        m = LlamaForCausalLM(cfg)

    # 2) Stream weights tensor by tensor: read on CPU, then either
    #    (a) quantize the 7 projections per layer (≈87% of Llama-3-8B params) straight onto the GPU, or
    #    (b) cast to the serving dtype and move to the GPU.
    #    The full-precision model never exists in host RAM or VRAM all at once.
    quant_keys = set()
    if quantization:
        for i, layer in enumerate(m.model.layers):
            for parent_name, parent in (("self_attn", layer.self_attn), ("mlp", layer.mlp)):
                quant_keys |= {f"model.layers.{i}.{parent_name}.{n}.weight" for n in QUANT_TARGETS if hasattr(parent, n)}
    for key, t in _iter_tensors(model_dir):
        if key.endswith("rotary_emb.inv_freq"):
            continue
        if key in quant_keys:
            parent_key, _, _ = key.rpartition(".")
            parent_name, _, proj = parent_key.rpartition(".")
            setattr(m.get_submodule(parent_name), proj, quantize_linear(t, quantization, dt, dev))
            continue
        try:
            m.get_parameter(key)
        except AttributeError:
            log.warning("unexpected key in checkpoint: %s", key)
            continue
        _set_param(m, key, t.to(device=dev, dtype=dt) if t.is_floating_point() else t.to(dev))
        del t

    # 3) Tied embeddings (Llama 3.2 1B/3B, SmolLM2): lm_head shares the embedding matrix — no extra memory.
    if cfg.tie_word_embeddings or m.lm_head.weight.is_meta:
        m.lm_head.weight = m.model.embed_tokens.weight
    still_meta = [n for n, p in m.named_parameters() if p.is_meta]
    if still_meta:
        raise RuntimeError(f"weights missing for: {still_meta[:5]}")
    m.init_buffers(dev)
    m.eval().requires_grad_(False)

    # 4) Multi-LoRA slots on top of the (possibly quantized) frozen base.
    inject_multi_lora(m, lora_slots, lora_max_rank, lora_targets, dtype=dt, device=dev)
    return m, load_tokenizer(model_dir, cfg)


# --------------------------------------------------------------------------- tokenizers
class ByteTokenizer:
    """Used by the tiny CPU test model: token = UTF-8 byte (0..255), 256 = BOS, 257 = EOS."""

    bos_id, eos_id = 256, 257

    def __init__(self):
        self.eos_ids = {self.eos_id}

    def encode(self, text: str) -> list:
        return [self.bos_id] + list(text.encode("utf-8"))

    def decode(self, ids) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, model_dir: str, cfg: ModelConfig):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.eos_ids = set(cfg.eos_token_id) | ({self.tok.eos_token_id} if self.tok.eos_token_id is not None else set())

    def encode(self, text: str) -> list:
        return self.tok.encode(text, add_special_tokens=True)

    def decode(self, ids) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


def load_tokenizer(model_dir: str, cfg: ModelConfig):
    meta = os.path.join(model_dir, "loramesh_tokenizer.json")
    if os.path.exists(meta) and json.load(open(meta)).get("type") == "byte":
        return ByteTokenizer()
    return HFTokenizer(model_dir, cfg)
