"""
The inference engine: continuous (iteration-level) batching over a slot-based KV cache,
with per-row LoRA routing, sampling, OOM recovery and fault injection.

One background thread owns the GPU. Each loop iteration:
    1. run queued commands (e.g. "preload adapter X")
    2. ADMIT: move waiting requests into the running set (acquire KV slot + adapter slot, PREFILL)
    3. DECODE: one batched forward for ALL running rows -> one new token per row
    4. retire finished rows immediately so their slots are reused next iteration

Guide: docs/03-engine-kv-cache-and-batching.md
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from . import metrics as M
from .adapters import AdapterError, AdapterRegistry
from .model import ForwardBatch, KVCache

log = logging.getLogger("loramesh.engine")
OOMError = torch.cuda.OutOfMemoryError


class QueueFull(Exception):
    pass


@dataclass
class TokenEvent:
    text: str
    finished: bool = False
    finish_reason: Optional[str] = None
    error: Optional[str] = None
    usage: Optional[dict] = None


@dataclass
class GenRequest:
    prompt_ids: list
    max_new_tokens: int = 64
    temperature: float = 0.7
    top_p: float = 0.95
    adapter: Optional[str] = None
    emit: Callable[[TokenEvent], None] = lambda ev: None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    arrival: float = field(default_factory=time.perf_counter)
    # runtime state (engine thread only)
    kv_slot: int = -1
    lora_slot: int = 0
    pos: int = 0
    generated: list = field(default_factory=list)
    sent_text: str = ""
    first_token_t: Optional[float] = None
    last_token_t: Optional[float] = None
    cancelled: bool = False
    done: bool = False

    @property
    def label(self):
        return self.adapter or "base"


class Engine:
    def __init__(self, model, tokenizer, registry: AdapterRegistry, *, max_batch: int = 8,
                 max_seq_len: int = 1024, max_prefills_per_step: int = 2, max_queue: int = 256):
        p = next(model.parameters())
        self.model, self.tok, self.registry = model, tokenizer, registry
        self.device, self.dtype = p.device, model.model.embed_tokens.weight.dtype
        self.max_batch, self.max_seq_len = max_batch, max_seq_len
        self.max_prefills, self.max_queue = max_prefills_per_step, max_queue
        self._check_vram(model.cfg, max_batch, max_seq_len)
        self.cache = KVCache(model.cfg, max_batch, max_seq_len, self.device, self.dtype)
        self.free_kv = list(range(max_batch - 1, -1, -1))
        self.waiting: deque = deque()
        self.running: list = []
        self.cv = threading.Condition()
        self.commands: deque = deque()
        self.batch_limit = max_batch           # shrinks after an OOM, regrows on success
        self.ok_steps = 0
        self.consecutive_ooms = 0
        self.healthy = True
        self.heartbeat = time.monotonic()
        self.draining = False
        self._prefilling: Optional[GenRequest] = None
        self._stop = False
        self._thread: Optional[threading.Thread] = None
        self.fault_oom = 0                     # inject N OOMs (testing)
        self.fault_hang_s = 0.0                # inject a hang (testing liveness)
        M.KV_SLOTS_FREE.set(len(self.free_kv))

    def _check_vram(self, cfg, max_batch, max_seq_len, headroom_gib: float = 1.0):
        """Fail fast, with advice, if the KV cache can't fit next to the weights (e.g. on an 8 GB laptop GPU)."""
        if self.device.type != "cuda":
            return
        elem = torch.finfo(self.dtype).bits // 8
        need = KVCache.bytes_needed(cfg, max_batch, max_seq_len, elem)
        free, total = torch.cuda.mem_get_info(self.device)
        budget = free - headroom_gib * 2**30          # keep room for activations + allocator slack
        per_token = need / (max_batch * max_seq_len)
        log.info("KV cache %.2f GiB (%d slots x %d tokens, %.0f KiB/token); GPU free %.2f of %.2f GiB",
                 need / 2**30, max_batch, max_seq_len, per_token / 1024, free / 2**30, total / 2**30)
        if need > budget:
            fit = max(int(budget // per_token), 0)
            raise RuntimeError(
                f"KV cache needs {need / 2**30:.2f} GiB but only {max(budget, 0) / 2**30:.2f} GiB is free after the "
                f"weights (keeping {headroom_gib} GiB headroom). Room for ~{fit} cached tokens in total: try "
                f"MAX_BATCH={max(1, fit // max_seq_len)} with MAX_SEQ_LEN={max_seq_len}, or MAX_SEQ_LEN={max(64, fit // max_batch)} "
                f"with MAX_BATCH={max_batch}, or a smaller/quantized model.")

    # ------------------------------------------------------------------ public API (any thread)
    def submit(self, req: GenRequest):
        room = self.max_seq_len - len(req.prompt_ids)
        if room < 1:
            raise ValueError(f"prompt has {len(req.prompt_ids)} tokens; max_seq_len is {self.max_seq_len}")
        req.max_new_tokens = max(1, min(req.max_new_tokens, room))
        with self.cv:
            if len(self.waiting) >= self.max_queue:
                raise QueueFull()
            self.waiting.append(req)
            M.QUEUE_DEPTH.set(len(self.waiting))
            self.cv.notify()

    def cancel(self, req: GenRequest):
        req.cancelled = True          # engine thread notices on its next iteration

    def call_in_loop(self, fn) -> Future:
        fut: Future = Future()
        with self.cv:
            self.commands.append((fn, fut))
            self.cv.notify()
        return fut

    def inflight(self) -> int:
        return len(self.waiting) + len(self.running)

    def stats(self) -> dict:
        return {"queue_depth": len(self.waiting), "running": len(self.running), "kv_slots_free": len(self.free_kv),
                "max_batch": self.max_batch, "batch_limit": self.batch_limit,
                "resident_adapters": self.registry.resident(), "healthy": self.healthy, "draining": self.draining}

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="engine", daemon=True)
        self._thread.start()

    def stop(self, timeout=5.0):
        self._stop = True
        with self.cv:
            self.cv.notify()
        if self._thread:
            self._thread.join(timeout)

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------ engine thread
    def _loop(self):
        torch.set_grad_enabled(False)
        while not self._stop:
            self.heartbeat = time.monotonic()
            if self.fault_hang_s:
                t, self.fault_hang_s = self.fault_hang_s, 0.0
                time.sleep(t)
            with self.cv:
                if not (self.waiting or self.running or self.commands):
                    self.cv.wait(timeout=0.5)
                    continue
                cmds = list(self.commands); self.commands.clear()
            for fn, fut in cmds:
                try:
                    fut.set_result(fn())
                except Exception as e:  # noqa: BLE001
                    fut.set_exception(e)
            try:
                with torch.inference_mode():
                    self._admit()
                    if self.running:
                        self._decode_step()
                self.consecutive_ooms = 0
                self.ok_steps += 1
                if self.ok_steps % 50 == 0 and self.batch_limit < self.max_batch:
                    self.batch_limit += 1        # additive increase after a multiplicative decrease
            except OOMError:
                self._recover_oom()
            except Exception as e:  # noqa: BLE001 — never let one bad batch kill the server
                log.exception("engine step failed")
                for r in list(self.running):
                    self._finish(r, "error", error=f"engine error: {e}")
            self._update_gauges()

    def _admit(self):
        admitted, skipped = 0, []
        while (self.waiting and len(self.running) < self.batch_limit and self.free_kv
               and admitted < self.max_prefills):
            with self.cv:
                req = self.waiting.popleft()
            if req.cancelled:
                self._finish(req, "cancelled"); continue
            if req.adapter:
                if not self.registry.can_acquire(req.adapter):
                    skipped.append(req); continue     # all adapter slots pinned; let others pass
                try:
                    req.lora_slot = self.registry.acquire(req.adapter)
                except AdapterError as e:
                    self._finish(req, "error", error=str(e)); continue
            req.kv_slot = self.free_kv.pop()
            self._prefilling = req
            self._prefill(req)
            self._prefilling = None
            if not req.done:
                self.running.append(req)
            admitted += 1
        if skipped:
            with self.cv:
                self.waiting.extendleft(reversed(skipped))

    def _set_lora(self, rows):
        idx = [r.lora_slot for r in rows]
        self.model.lora_state.indices = torch.tensor(idx, device=self.device)
        self.model.lora_state.any_active = any(idx)

    def _prefill(self, req: GenRequest):
        T = len(req.prompt_ids)
        ids = torch.tensor([req.prompt_ids], device=self.device)
        fb = ForwardBatch(positions=torch.arange(T, device=self.device)[None],
                          slots=torch.tensor([req.kv_slot], device=self.device), is_prefill=True, cache=self.cache)
        self._set_lora([req])
        logits = self.model(ids, fb)[:, -1]
        M.PROMPT_TOKENS.labels(req.label).inc(T)
        req.pos = T
        self._append(req, int(self._sample(logits, [req])[0]))

    def _decode_step(self):
        if self.fault_oom > 0:
            self.fault_oom -= 1
            raise OOMError("injected CUDA out of memory (fault injection)")
        rows = [r for r in self.running if not r.cancelled]
        for r in list(self.running):
            if r.cancelled:
                self._finish(r, "cancelled")
        if not rows:
            return
        dev = self.device
        ids = torch.tensor([[r.generated[-1]] for r in rows], device=dev)
        pos = torch.tensor([[r.pos] for r in rows], device=dev)
        fb = ForwardBatch(positions=pos, slots=torch.tensor([r.kv_slot for r in rows], device=dev),
                          is_prefill=False, cache=self.cache, kv_len=max(r.pos for r in rows) + 1)
        self._set_lora(rows)
        logits = self.model(ids, fb)[:, -1]
        toks = self._sample(logits, rows).tolist()
        M.BATCH.observe(len(rows))
        for r, t in zip(rows, toks):
            r.pos += 1
            self._append(r, t)

    @staticmethod
    def _sample(logits: torch.Tensor, rows) -> torch.Tensor:
        """Per-row temperature + nucleus (top-p) sampling; temperature 0 = greedy."""
        temps = torch.tensor([max(r.temperature, 0.0) for r in rows], device=logits.device)
        greedy = logits.argmax(-1)
        if bool((temps == 0).all()):
            return greedy
        probs = torch.softmax(logits / temps.clamp(min=1e-5)[:, None], dim=-1)
        sp, si = probs.sort(-1, descending=True)
        top_p = torch.tensor([r.top_p for r in rows], device=logits.device)[:, None]
        # drop tokens once the probability mass BEFORE them already exceeds top_p
        sp = sp.masked_fill((sp.cumsum(-1) - sp) > top_p, 0.0)
        choice = si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)).squeeze(-1)
        return torch.where(temps == 0, greedy, choice)

    def _append(self, r: GenRequest, tok: int):
        now = time.perf_counter()
        if r.first_token_t is None:
            r.first_token_t = now
            M.TTFT.labels(r.label).observe(now - r.arrival)
        else:
            M.ITL.observe(now - r.last_token_t)
        r.last_token_t = now
        M.GEN_TOKENS.labels(r.label).inc()
        reason = None
        if tok in self.tok.eos_ids:
            reason = "stop"
        else:
            r.generated.append(tok)
            if len(r.generated) >= r.max_new_tokens or r.pos + 1 >= self.max_seq_len:
                reason = "length"
        # Incremental detokenization: decode everything, send only the new suffix.
        text = self.tok.decode(r.generated)
        if reason or not text.endswith("�"):   # hold back half-finished UTF-8 sequences
            piece, r.sent_text = text[len(r.sent_text):], text
            if piece:
                r.emit(TokenEvent(piece))
        if reason:
            self._finish(r, reason)

    def _finish(self, r: GenRequest, reason: str, error: Optional[str] = None):
        if r.done:
            return
        r.done = True
        if r in self.running:
            self.running.remove(r)
        if r.kv_slot >= 0:
            self.free_kv.append(r.kv_slot); r.kv_slot = -1
        if r.lora_slot:
            self.registry.release(r.adapter); r.lora_slot = 0
        status = "error" if error else reason
        M.REQUESTS.labels(r.label, status).inc()
        M.E2E.labels(r.label).observe(time.perf_counter() - r.arrival)
        usage = {"prompt_tokens": len(r.prompt_ids), "completion_tokens": len(r.generated),
                 "ttft_ms": round(1e3 * (r.first_token_t - r.arrival), 2) if r.first_token_t else None}
        r.emit(TokenEvent("", finished=True, finish_reason=reason, error=error, usage=usage))

    def _recover_oom(self):
        """Shed the most recent work, shrink the batch cap, free cached blocks. 3 in a row -> unhealthy."""
        M.OOM_EVENTS.inc()
        self.consecutive_ooms += 1
        victim = self._prefilling or (self.running[-1] if self.running else None)
        self._prefilling = None
        if victim:
            self._finish(victim, "error", error="server out of memory; please retry")
        self.batch_limit = max(1, len(self.running))   # multiplicative decrease
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        log.warning("OOM recovered (consecutive=%d), batch_limit=%d", self.consecutive_ooms, self.batch_limit)
        if self.consecutive_ooms >= 3:
            self.healthy = False   # liveness probe fails -> kubelet restarts the container

    def _update_gauges(self):
        M.QUEUE_DEPTH.set(len(self.waiting))
        M.RUNNING.set(len(self.running))
        M.KV_SLOTS_FREE.set(len(self.free_kv))
        if self.device.type == "cuda":
            M.GPU_MEM.labels("allocated").set(torch.cuda.memory_allocated(self.device))
            M.GPU_MEM.labels("reserved").set(torch.cuda.memory_reserved(self.device))
