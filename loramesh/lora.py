"""
Multi-LoRA: one frozen base weight W shared by everyone, plus a small pool of
low-rank adapter "slots" living on the GPU. Every row of a batch carries the slot
index of its adapter, so ONE forward pass serves many adapters at once.

    y_b = W x_b + s_{a(b)} * B_{a(b)} (A_{a(b)} x_b)

where a(b) is row b's adapter slot, A in R^{r x d_in}, B in R^{d_out x r}, s = alpha/r.
Slot 0 is the "null adapter" (all zeros) so base-model requests ride in the same batch.

Guide: docs/01-transformer-and-lora-math.md
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRABatchState:
    """Shared by every MultiLoRALinear in a model. The engine sets `indices` before each forward."""

    def __init__(self):
        self.indices: Optional[torch.Tensor] = None   # [B] long, slot per row
        self.any_active: bool = False


class MultiLoRALinear(nn.Module):
    def __init__(self, base: nn.Module, in_features: int, out_features: int,
                 num_slots: int, max_rank: int, state: LoRABatchState, dtype, device):
        super().__init__()
        self.base = base  # nn.Linear, or a quantized linear; never modified
        self.in_features, self.out_features = in_features, out_features
        n = num_slots + 1  # +1 for the null slot 0
        # Stacked adapter weights; rank zero-padded up to max_rank (padding is exact: zeros add nothing).
        self.register_buffer("lora_A", torch.zeros(n, max_rank, in_features, dtype=dtype, device=device), persistent=False)
        self.register_buffer("lora_B", torch.zeros(n, out_features, max_rank, dtype=dtype, device=device), persistent=False)
        self.register_buffer("scaling", torch.zeros(n, dtype=dtype, device=device), persistent=False)
        self.state = state

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x [B,T,in]
        y = self.base(x)
        st = self.state
        if not st.any_active or st.indices is None:
            return y
        idx = st.indices
        A = self.lora_A[idx]              # gather per row: [B, r, in]
        Bm = self.lora_B[idx]             # [B, out, r]
        h = torch.bmm(x.to(A.dtype), A.transpose(1, 2))      # [B,T,r]   = x A^T   (shrink)
        d = torch.bmm(h, Bm.transpose(1, 2))                 # [B,T,out] = h B^T   (expand)
        return y + (d * self.scaling[idx][:, None, None]).to(y.dtype)

    @torch.no_grad()
    def write_slot(self, slot: int, A: Optional[torch.Tensor], B: Optional[torch.Tensor], scale: float):
        """Copy one adapter's matrices into a slot (A [r,in], B [out,r]); None clears the slot."""
        self.lora_A[slot].zero_()
        self.lora_B[slot].zero_()
        self.scaling[slot] = 0.0
        if A is None:
            return
        r = A.shape[0]
        self.lora_A[slot, :r].copy_(A)
        self.lora_B[slot, :, :r].copy_(B)
        self.scaling[slot] = scale


def inject_multi_lora(model: nn.Module, num_slots: int, max_rank: int,
                      targets=DEFAULT_TARGETS, dtype=None, device=None) -> LoRABatchState:
    """Wrap every target projection in every decoder layer, PEFT-style. Returns the shared state."""
    state = LoRABatchState()
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in targets:
                if not hasattr(parent, name):
                    continue
                base = getattr(parent, name)
                in_f = getattr(base, "in_features")
                out_f = getattr(base, "out_features")
                dev = device or next(model.parameters()).device
                dt = dtype or model.model.embed_tokens.weight.dtype
                setattr(parent, name, MultiLoRALinear(base, in_f, out_f, num_slots, max_rank, state, dt, dev))
    model.lora_state = state
    model.lora_targets = tuple(targets)
    model.lora_max_rank = max_rank
    return state


def lora_modules(model) -> dict:
    """{(layer_idx, proj_name): MultiLoRALinear}"""
    out = {}
    for i, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, layer.mlp):
            for name, mod in parent.named_children():
                if isinstance(mod, MultiLoRALinear):
                    out[(i, name)] = mod
    return out


# --------------------------------------------------------------------------- PEFT format
_KEY = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+_proj)\.lora_([AB])(?:\.default)?\.weight$")


@dataclass
class LoRAWeights:
    name: str
    rank: int
    alpha: float
    scale: float
    targets: tuple
    tensors: dict   # {(layer, proj): (A [r,in], B [out,r])}

    def nbytes(self) -> int:
        return sum(a.numel() * a.element_size() + b.numel() * b.element_size() for a, b in self.tensors.values())


def load_peft_adapter(path: str, name: Optional[str] = None) -> LoRAWeights:
    """Read a standard PEFT adapter dir: adapter_config.json + adapter_model.safetensors."""
    from safetensors.torch import load_file

    with open(os.path.join(path, "adapter_config.json")) as f:
        cfg = json.load(f)
    r, alpha = int(cfg["r"]), float(cfg.get("lora_alpha", cfg["r"]))
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    raw = load_file(os.path.join(path, "adapter_model.safetensors"))
    parts: dict = {}
    for k, t in raw.items():
        m = _KEY.search(k)
        if not m:
            continue
        layer, proj, ab = int(m.group(1)), m.group(2), m.group(3)
        parts.setdefault((layer, proj), {})[ab] = t
    tensors = {key: (v["A"], v["B"]) for key, v in parts.items() if "A" in v and "B" in v}
    if not tensors:
        raise ValueError(f"no LoRA tensors found in {path}")
    targets = tuple(sorted({p for _, p in tensors}))
    return LoRAWeights(name or os.path.basename(path.rstrip("/")), r, alpha, scale, targets, tensors)


def save_peft_adapter(path: str, w: LoRAWeights, base_model: str = "") -> None:
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    flat = {}
    for (layer, proj), (A, B) in w.tensors.items():
        parent = "mlp" if proj in ("gate_proj", "up_proj", "down_proj") else "self_attn"
        pre = f"base_model.model.model.layers.{layer}.{parent}.{proj}"
        flat[f"{pre}.lora_A.weight"] = A.contiguous()
        flat[f"{pre}.lora_B.weight"] = B.contiguous()
    save_file(flat, os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "r": w.rank, "lora_alpha": w.alpha, "target_modules": list(w.targets),
                   "base_model_name_or_path": base_model, "use_rslora": False, "bias": "none"}, f, indent=2)
