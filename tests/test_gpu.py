"""
GPU checks — skipped automatically without CUDA. Run on the laptop:  pytest -q -s tests/test_gpu.py
Confirms: the torch build has kernels for this GPU, bf16 works, our model matches CPU results on the GPU,
multi-LoRA batching works on the GPU, which SDPA kernels are usable, and the VRAM preflight check.
"""
import os
import threading

import pytest
import torch

from loramesh.adapters import AdapterRegistry
from loramesh.engine import Engine, GenRequest
from loramesh.loader import load_model
from loramesh.model import ForwardBatch, KVCache

ROOT = os.path.join(os.path.dirname(__file__), "..", "artifacts")
TINY = os.path.join(ROOT, "tiny-llama")
ALL7 = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
pytestmark = [pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU"),
              pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "adapters")), reason="run `make artifacts` first")]


def logits(device, dtype):
    m, _ = load_model(TINY, device=device, dtype=dtype, lora_slots=1, lora_targets=ALL7)
    ids = [256] + list(b"the cat sat on the mat. the dog")
    cache = KVCache(m.cfg, 1, 64, device, getattr(torch, dtype))
    fb = ForwardBatch(torch.arange(len(ids), device=device)[None], torch.tensor([0], device=device), True, cache)
    m.lora_state.indices, m.lora_state.any_active = torch.tensor([0], device=device), False
    with torch.no_grad():
        return m(torch.tensor([ids], device=device), fb, last_only=False)[0].float().cpu()


def test_gpu_info_and_kernels():
    p = torch.cuda.get_device_properties(0)
    print(f"\n{p.name}: sm_{p.major}{p.minor}, {p.total_memory / 2**30:.1f} GiB, torch {torch.__version__}")
    x = torch.randn(256, 256, device="cuda")
    assert torch.isfinite(x @ x).all()             # fails here if the wheel lacks kernels for this GPU (e.g. cu124 on RTX 50)
    assert torch.cuda.is_bf16_supported()


def test_gpu_matches_cpu():
    ref = logits("cpu", "float32")
    assert torch.allclose(logits("cuda", "float32"), ref, atol=1e-3)
    bf = logits("cuda", "bfloat16")
    assert (bf.argmax(-1) == ref.argmax(-1)).float().mean() > 0.9   # bf16 rounds, top-1 should agree


def test_sdpa_backends_report():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = k = v = torch.randn(1, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
    for b in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(b):
                torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
            print(f"  {b.name}: available")
        except RuntimeError as e:
            print(f"  {b.name}: not available ({str(e).splitlines()[0][:80]})")


def test_multi_lora_engine_on_gpu():
    m, tok = load_model(TINY, device="cuda", dtype="float32", lora_slots=3, lora_targets=ALL7)
    eng = Engine(m, tok, AdapterRegistry(m, os.path.join(ROOT, "adapters"), 3), max_batch=4, max_seq_len=256)
    eng.start()
    try:
        out, done = {}, {}
        for a in ["pirate", "count"]:
            done[a], out[a] = threading.Event(), []
            def emit(ev, a=a):
                out[a].append(ev.text)
                if ev.finished:
                    done[a].set()
            eng.submit(GenRequest(tok.encode("the cat sat on the mat."), 16, 0.0, 1.0, a, emit))
        assert all(d.wait(30) for d in done.values())
        assert "matey" in "".join(out["pirate"]) and "1 2 3" in "".join(out["count"])
    finally:
        eng.stop()


def test_vram_preflight_rejects_oversized_cache():
    m, tok = load_model(TINY, device="cuda", dtype="bfloat16", lora_slots=1, lora_targets=ALL7)
    with pytest.raises(RuntimeError, match="KV cache needs"):
        Engine(m, tok, AdapterRegistry(m, os.path.join(ROOT, "adapters"), 1), max_batch=100_000, max_seq_len=100_000)
