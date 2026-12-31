"""
Weight-only quantization of the frozen base model.

* int8  : pure-PyTorch, per-output-channel symmetric quantization. Runs anywhere
          (CPU included) so the math is testable; dequantizes on the fly.
* nf4   : bitsandbytes 4-bit NormalFloat (QLoRA's format). CUDA only.
* AWQ / FP8 checkpoints are best served through vLLM (see docs/02).

LoRA adapters stay in full precision on top of the quantized base, the same idea as QLoRA.

Guide: docs/02-quantization-and-gpu-kernels.md
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Int8WeightLinear(nn.Module):
    """
    q_ij = round(W_ij / s_i),  s_i = max_j |W_ij| / 127     (one scale per output row i)
    y = x (q * s)^T            (dequantize, then matmul in the activation dtype)
    Max abs error per element <= s_i / 2.
    """

    def __init__(self, weight: torch.Tensor):
        super().__init__()
        w = weight.detach().float()
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.clamp(torch.round(w / scale), -127, 127).to(torch.int8)
        self.register_buffer("qweight", q)
        self.register_buffer("scale", scale.to(weight.dtype))
        self.out_features, self.in_features = weight.shape

    def forward(self, x):
        w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, w)


def make_nf4_linear(weight: torch.Tensor, compute_dtype, device):
    import bitsandbytes as bnb  # CUDA-only dependency, imported lazily

    out_f, in_f = weight.shape
    lin = bnb.nn.Linear4bit(in_f, out_f, bias=False, compute_dtype=compute_dtype, quant_type="nf4")
    lin.weight = bnb.nn.Params4bit(weight.to(torch.float16).cpu(), requires_grad=False, quant_type="nf4")
    return lin.to(device)  # quantization happens on the .to(cuda) call


def quantize_linear(weight: torch.Tensor, method: str, compute_dtype, device) -> nn.Module:
    if method == "int8":
        return Int8WeightLinear(weight.to(device=device, dtype=compute_dtype))
    if method == "nf4":
        return make_nf4_linear(weight, compute_dtype, device)
    raise ValueError(f"unknown quantization {method!r}")
