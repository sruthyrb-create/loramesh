"""Stage 2 tests: continuous batching, adapter LRU, OOM recovery.  pytest -q tests/test_engine.py"""
import os
import threading

import pytest
import torch

from loramesh.adapters import AdapterRegistry
from loramesh.engine import Engine, GenRequest
from loramesh.loader import load_model

ROOT = os.path.join(os.path.dirname(__file__), "..", "artifacts")
TINY = os.path.join(ROOT, "tiny-llama")
ALL7 = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(ROOT, "adapters")), reason="build artifacts first")
PROMPT = "the cat sat on the mat."


def make_engine(slots=2, max_batch=4):
    m, tok = load_model(TINY, device="cpu", dtype="float32", lora_slots=slots, lora_max_rank=16, lora_targets=ALL7)
    reg = AdapterRegistry(m, os.path.join(ROOT, "adapters"), num_slots=slots)
    eng = Engine(m, tok, reg, max_batch=max_batch, max_seq_len=256)
    eng.start()
    return eng, tok


def run(eng, tok, prompt, adapter=None, n=24, temperature=0.0):
    done = threading.Event()
    out = {"text": "", "final": None}

    def emit(ev):
        out["text"] += ev.text
        if ev.finished:
            out["final"] = ev; done.set()

    req = GenRequest(tok.encode(prompt), n, temperature, 1.0, adapter, emit)
    eng.submit(req)
    return req, out, done


def test_adapters_change_behaviour_in_one_batch():
    eng, tok = make_engine(slots=3)
    try:
        jobs = {a: run(eng, tok, PROMPT, a) for a in [None, "shout", "pirate", "count"]}
        for _, _, d in jobs.values():
            assert d.wait(30)
        texts = {a: o["text"] for a, (_, o, _) in jobs.items()}
        print(texts)
        assert "arr matey" in texts["pirate"]
        assert "1 2 3 4 5" in texts["count"]
        assert texts["shout"].strip()[:10].isupper()
        assert "matey" not in texts[None] and "1 2 3" not in texts[None]
    finally:
        eng.stop()


def test_batched_equals_sequential_greedy():
    """Greedy output must not depend on what else is in the batch (continuous batching is exact)."""
    eng, tok = make_engine()
    try:
        prompts = ["the dog", "a small fox jumped over", "my friend"]
        solo = []
        for p in prompts:
            _, o, d = run(eng, tok, p); d.wait(30); solo.append(o["text"])
        jobs = [run(eng, tok, p) for p in prompts]
        for _, _, d in jobs:
            d.wait(30)
        assert [o["text"] for _, o, _ in jobs] == solo
    finally:
        eng.stop()


def test_lru_eviction_with_two_slots():
    eng, tok = make_engine(slots=2)
    try:
        for a in ["shout", "pirate", "count", "pirate"]:
            _, o, d = run(eng, tok, PROMPT, a, n=8); assert d.wait(30)
        assert eng.registry.resident() == ["count", "pirate"]   # shout was least recently used
    finally:
        eng.stop()


def test_oom_recovery_sheds_one_request_and_keeps_serving():
    eng, tok = make_engine()
    try:
        eng.fault_oom = 1
        jobs = [run(eng, tok, PROMPT, None, n=16) for _ in range(3)]
        for _, _, d in jobs:
            assert d.wait(30)
        errors = [o["final"].error for _, o, _ in jobs if o["final"].error]
        assert len(errors) == 1 and "out of memory" in errors[0]
        assert eng.healthy
        _, o, d = run(eng, tok, PROMPT); d.wait(30)
        assert o["final"].error is None
    finally:
        eng.stop()


def test_three_consecutive_ooms_mark_unhealthy():
    eng, tok = make_engine()
    try:
        eng.fault_oom = 3
        jobs = [run(eng, tok, PROMPT, None, n=40) for _ in range(4)]
        for _, _, d in jobs:
            d.wait(30)
        assert not eng.healthy
    finally:
        eng.stop()


def test_unknown_adapter_errors_cleanly():
    eng, tok = make_engine()
    try:
        _, o, d = run(eng, tok, PROMPT, "nope"); d.wait(10)
        assert "unknown adapter" in o["final"].error
        assert len(eng.free_kv) == eng.max_batch
    finally:
        eng.stop()
