"""
Correctness tests for Stage 1/2. Run:  pytest -q tests/test_model_math.py
Requires: python scripts/make_tiny_model.py && the three train_lora.py adapters.
"""
import os

import pytest
import torch

from loramesh.loader import load_model
from loramesh.lora import load_peft_adapter, lora_modules
from loramesh.model import ForwardBatch, KVCache
from loramesh.quant import Int8WeightLinear

ROOT = os.path.join(os.path.dirname(__file__), "..", "artifacts")
TINY = os.path.join(ROOT, "tiny-llama")
ADAPTERS = ["shout", "pirate", "count"]
pytestmark = pytest.mark.skipif(not os.path.isdir(TINY), reason="run scripts/make_tiny_model.py first")


def prompt_ids(text):
    return [256] + list(text.encode())


@pytest.fixture(scope="module")
def ours():
    m, tok = load_model(TINY, device="cpu", dtype="float32", lora_slots=3, lora_max_rank=16,
                        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
    return m


def full_logits(m, ids, slot=0):
    """Prefill a whole sequence and return logits at every position."""
    cache = KVCache(m.cfg, 2, 256, "cpu", torch.float32)
    x = torch.tensor([ids])
    fb = ForwardBatch(positions=torch.arange(len(ids))[None], slots=torch.tensor([slot]), is_prefill=True, cache=cache)
    return m(x, fb, last_only=False)[0]


def set_adapters(m, per_row_slots):
    m.lora_state.indices = torch.tensor(per_row_slots)
    m.lora_state.any_active = any(s > 0 for s in per_row_slots)


def test_matches_huggingface(ours):
    from transformers import LlamaForCausalLM as HF

    hf = HF.from_pretrained(TINY).eval()
    ids = prompt_ids("the cat sat on the mat. the dog")
    set_adapters(ours, [0])
    with torch.no_grad():
        a = full_logits(ours, ids)
        b = hf(torch.tensor([ids])).logits[0]
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_kv_cache_decode_equals_full_forward(ours):
    """Prefill a prefix, then decode token by token; each step must equal the full-sequence logits."""
    ids = prompt_ids("a bird looked at the moon.")
    set_adapters(ours, [0])
    with torch.no_grad():
        ref = full_logits(ours, ids)
        cache = KVCache(ours.cfg, 1, 128, "cpu", torch.float32)
        P = 5
        fb = ForwardBatch(torch.arange(P)[None], torch.tensor([0]), True, cache)
        out = [ours(torch.tensor([ids[:P]]), fb)[0, -1]]
        for p in range(P, len(ids)):
            fb = ForwardBatch(torch.tensor([[p]]), torch.tensor([0]), False, cache, kv_len=p + 1)
            out.append(ours(torch.tensor([[ids[p]]]), fb)[0, -1])
    assert torch.allclose(torch.stack(out), ref[P - 1:], atol=1e-4)


def test_ragged_batched_decode(ours):
    """Two rows at different lengths decoded in ONE batch must equal decoding them separately."""
    seqs = [prompt_ids("the cat"), prompt_ids("my friend walked to the")]
    set_adapters(ours, [0, 0])
    with torch.no_grad():
        cache = KVCache(ours.cfg, 2, 128, "cpu", torch.float32)
        for s, ids in enumerate(seqs):
            fb = ForwardBatch(torch.arange(len(ids) - 1)[None], torch.tensor([s]), True, cache)
            set_adapters(ours, [0]); ours(torch.tensor([ids[:-1]]), fb)
        pos = torch.tensor([[len(seqs[0]) - 1], [len(seqs[1]) - 1]])
        fb = ForwardBatch(pos, torch.tensor([0, 1]), False, cache, kv_len=int(pos.max()) + 1)
        set_adapters(ours, [0, 0])
        batched = ours(torch.tensor([[seqs[0][-1]], [seqs[1][-1]]]), fb)[:, -1]
        single = torch.stack([full_logits(ours, ids)[-1] for ids in seqs])
    assert torch.allclose(batched, single, atol=1e-4)


def test_multi_lora_batch_matches_peft(ours):
    """Rows using DIFFERENT adapters in one forward == PEFT model with each adapter alone."""
    from peft import PeftModel
    from transformers import LlamaForCausalLM as HF

    mods = lora_modules(ours)
    for slot, name in enumerate(ADAPTERS, start=1):
        w = load_peft_adapter(os.path.join(ROOT, "adapters", name))
        for key, mod in mods.items():
            A, B = w.tensors[key]
            mod.write_slot(slot, A, B, w.scale)

    ids = prompt_ids("the robot ran to the park.")
    T = len(ids)
    with torch.no_grad():
        cache = KVCache(ours.cfg, 4, 64, "cpu", torch.float32)
        x = torch.tensor([ids] * 4)
        fb = ForwardBatch(torch.arange(T)[None].repeat(4, 1), torch.arange(4), True, cache)
        set_adapters(ours, [0, 1, 2, 3])          # base, shout, pirate, count — one batch
        mixed = ours(x, fb, last_only=False)
        for row, name in enumerate([None] + ADAPTERS):
            hf = HF.from_pretrained(TINY).eval()
            if name:
                hf = PeftModel.from_pretrained(hf, os.path.join(ROOT, "adapters", name)).eval()
            ref = hf(torch.tensor([ids])).logits[0]
            assert torch.allclose(mixed[row], ref, atol=1e-4), (name, (mixed[row] - ref).abs().max())
    set_adapters(ours, [0])


def test_lora_equals_merged_weight():
    """W x + s B A x == (W + s B A) x — the identity that lets adapters be 'merged' offline."""
    torch.manual_seed(0)
    W, A, B, x, s = torch.randn(64, 32), torch.randn(8, 32), torch.randn(64, 8), torch.randn(5, 32), 2.0
    assert torch.allclose(x @ W.T + s * (x @ A.T) @ B.T, x @ (W + s * B @ A).T, atol=1e-4)


def test_int8_quant_error_bound():
    torch.manual_seed(0)
    W = torch.randn(256, 128)
    q = Int8WeightLinear(W)
    deq = q.qweight.float() * q.scale
    assert ((deq - W).abs() <= q.scale / 2 + 1e-6).all()
    x = torch.randn(4, 128)
    rel = (q(x) - x @ W.T).norm() / (x @ W.T).norm()
    assert rel < 0.01
