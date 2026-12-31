"""
GPU worker: an HTTP server in front of one Engine (one model replica = one pod = one GPU).

    POST /v1/completions        OpenAI-style completions, SSE streaming or JSON
    GET  /v1/adapters           adapters on disk + resident in GPU slots
    POST /v1/adapters/{n}/load  pre-warm an adapter into a GPU slot
    GET  /state                 compact load report polled by the gateway
    GET  /healthz               liveness  (process + engine thread alive, not wedged)
    GET  /readyz                readiness (model loaded, healthy, not draining)
    POST /admin/drain           stop taking new work, finish in-flight (called by preStop)
    POST /admin/fault           inject OOM / hang (only if ENABLE_FAULT_INJECTION=1)
    GET  /metrics               Prometheus

Run:  MODEL=artifacts/tiny-llama ADAPTER_DIR=artifacts/adapters python -m loramesh.worker
Guide: docs/04-worker-api.md
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from . import metrics as M
from .adapters import AdapterRegistry
from .engine import Engine, GenRequest, QueueFull, TokenEvent

log = logging.getLogger("loramesh.worker")


def _env(name, default, cast=str):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


@dataclass
class Settings:
    model: str = field(default_factory=lambda: _env("MODEL", "artifacts/tiny-llama"))
    adapter_dir: str = field(default_factory=lambda: _env("ADAPTER_DIR", "artifacts/adapters"))
    lora_slots: int = field(default_factory=lambda: _env("LORA_SLOTS", 4, int))
    lora_max_rank: int = field(default_factory=lambda: _env("LORA_MAX_RANK", 16, int))
    lora_targets: str = field(default_factory=lambda: _env("LORA_TARGETS", "q_proj,k_proj,v_proj,o_proj"))
    quantization: Optional[str] = field(default_factory=lambda: _env("QUANTIZATION", None))
    dtype: Optional[str] = field(default_factory=lambda: _env("DTYPE", None))
    device: Optional[str] = field(default_factory=lambda: _env("DEVICE", None))
    max_batch: int = field(default_factory=lambda: _env("MAX_BATCH", 8, int))
    max_seq_len: int = field(default_factory=lambda: _env("MAX_SEQ_LEN", 1024, int))
    max_queue: int = field(default_factory=lambda: _env("MAX_QUEUE", 64, int))
    preload: str = field(default_factory=lambda: _env("PRELOAD_ADAPTERS", ""))
    pod_name: str = field(default_factory=lambda: _env("POD_NAME", socket.gethostname()))
    fault_injection: bool = field(default_factory=lambda: _env("ENABLE_FAULT_INJECTION", "0") == "1")
    liveness_stall_s: float = field(default_factory=lambda: _env("LIVENESS_STALL_S", 30.0, float))


class CompletionIn(BaseModel):
    prompt: str
    max_tokens: int = Field(64, ge=1, le=4096)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    stream: bool = False
    adapter: Optional[str] = None
    model: Optional[str] = None      # OpenAI clients put the adapter name here


class Worker:
    def __init__(self, s: Settings):
        self.s = s
        self.engine: Optional[Engine] = None
        self.load_error: Optional[str] = None
        self.started = time.time()

    def load(self):
        from .loader import load_model

        t0 = time.time()
        model, tok = load_model(self.s.model, self.s.device, self.s.dtype, self.s.quantization,
                                self.s.lora_slots, self.s.lora_max_rank, tuple(self.s.lora_targets.split(",")))
        reg = AdapterRegistry(model, self.s.adapter_dir, self.s.lora_slots)
        eng = Engine(model, tok, reg, max_batch=self.s.max_batch, max_seq_len=self.s.max_seq_len,
                     max_queue=self.s.max_queue)
        eng.start()
        for name in filter(None, self.s.preload.split(",")):
            eng.call_in_loop(lambda n=name: (reg.acquire(n), reg.release(n))).result(timeout=120)
        self.engine = eng
        log.info("model %s ready in %.1fs (pod %s)", self.s.model, time.time() - t0, self.s.pod_name)

    # -- probe logic ---------------------------------------------------------
    def live(self) -> tuple:
        if self.load_error:
            return False, f"load failed: {self.load_error}"
        e = self.engine
        if e is None:
            return True, "loading"                       # startupProbe covers slow loads
        if not e.alive():
            return False, "engine thread died"
        if not e.healthy:
            return False, "repeated OOM"
        stall = time.monotonic() - e.heartbeat
        if stall > self.s.liveness_stall_s:
            return False, f"engine stalled {stall:.0f}s"
        return True, "ok"

    def ready(self) -> tuple:
        e = self.engine
        if e is None:
            return False, (f"load failed: {self.load_error}" if self.load_error else "loading")
        if e.draining:
            return False, "draining"
        ok, why = self.live()
        return ok, why


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    s = settings or Settings()
    w = Worker(s)

    @asynccontextmanager
    async def lifespan(app):
        async def _load():
            try:
                await asyncio.to_thread(w.load)
            except Exception as e:  # noqa: BLE001
                log.exception("model load failed"); w.load_error = str(e)
        task = asyncio.create_task(_load())     # serve probes while the model loads
        yield
        task.cancel()
        if w.engine:
            w.engine.draining = True
            deadline = time.time() + 30
            while w.engine.inflight() and time.time() < deadline:
                await asyncio.sleep(0.2)
            w.engine.stop()

    app = FastAPI(title="loramesh-worker", lifespan=lifespan)
    app.state.worker = w

    def engine_or_503() -> Engine:
        ok, why = w.ready()
        if not ok:
            raise HTTPException(503, f"not ready: {why}", headers={"Retry-After": "1"})
        return w.engine

    @app.post("/v1/completions")
    async def completions(body: CompletionIn, request: Request, x_adapter: Optional[str] = Header(None)):
        eng = engine_or_503()
        adapter = body.adapter or x_adapter
        if not adapter and body.model and eng.registry.exists(body.model):
            adapter = body.model
        if adapter in ("", "base"):
            adapter = None
        if adapter and not eng.registry.exists(adapter):
            raise HTTPException(404, f"unknown adapter {adapter!r}")
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        req = GenRequest(eng.tok.encode(body.prompt), body.max_tokens, body.temperature, body.top_p, adapter,
                         emit=lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev))
        try:
            eng.submit(req)
        except QueueFull:
            raise HTTPException(429, "queue full", headers={"Retry-After": "1"})
        except ValueError as e:
            raise HTTPException(400, str(e))
        name = adapter or "base"
        headers = {"X-Pod": s.pod_name, "X-Request-Id": req.id}

        if not body.stream:
            parts, final = [], None
            try:
                while final is None:
                    ev: TokenEvent = await q.get()
                    parts.append(ev.text)
                    if ev.finished:
                        final = ev
            finally:
                if final is None:
                    eng.cancel(req)
            if final.error:
                raise HTTPException(503 if "memory" in final.error else 400, final.error)
            return JSONResponse({"id": req.id, "object": "text_completion", "model": name,
                                 "choices": [{"index": 0, "text": "".join(parts), "finish_reason": final.finish_reason}],
                                 "usage": final.usage}, headers=headers)

        async def sse():
            finished = False
            try:
                while True:
                    ev: TokenEvent = await q.get()
                    chunk = {"id": req.id, "object": "text_completion", "model": name,
                             "choices": [{"index": 0, "text": ev.text, "finish_reason": ev.finish_reason}]}
                    if ev.finished:
                        chunk["usage"] = ev.usage
                        if ev.error:
                            chunk["error"] = ev.error
                    yield f"data: {json.dumps(chunk)}\n\n"
                    if ev.finished:
                        finished = True
                        yield "data: [DONE]\n\n"
                        return
            finally:
                if not finished:          # client went away mid-stream: free the GPU slot now
                    eng.cancel(req)

        return StreamingResponse(sse(), media_type="text/event-stream", headers=headers)

    @app.get("/v1/adapters")
    async def adapters():
        eng = engine_or_503()
        return {"available": eng.registry.available(), "resident": eng.registry.resident(),
                "slots": eng.registry.num_slots}

    @app.post("/v1/adapters/{name}/load")
    async def load_adapter(name: str):
        eng = engine_or_503()
        if not eng.registry.exists(name):
            raise HTTPException(404, f"unknown adapter {name!r}")
        reg = eng.registry

        def warm():
            slot = reg.acquire(name)
            if slot is None:
                raise RuntimeError("all adapter slots are pinned by running requests")
            reg.release(name)
            return slot
        try:
            slot = await asyncio.wrap_future(eng.call_in_loop(warm))
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        return {"adapter": name, "slot": slot, "resident": reg.resident()}

    @app.get("/state")
    async def state():
        ready, why = w.ready()
        st = w.engine.stats() if w.engine else {}
        return {"pod": s.pod_name, "ready": ready, "reason": why, "model": s.model, **st}

    @app.get("/healthz")
    async def healthz():
        ok, why = w.live()
        return JSONResponse({"ok": ok, "reason": why}, status_code=200 if ok else 500)

    @app.get("/readyz")
    async def readyz():
        ok, why = w.ready()
        return JSONResponse({"ok": ok, "reason": why}, status_code=200 if ok else 503)

    @app.post("/admin/drain")
    async def drain():
        if w.engine:
            w.engine.draining = True
            M.DRAINING.set(1)
        return {"draining": True, "inflight": w.engine.inflight() if w.engine else 0}

    @app.get("/admin/drain")
    async def drain_status():
        e = w.engine
        return {"draining": bool(e and e.draining), "inflight": e.inflight() if e else 0}

    @app.post("/admin/fault")
    async def fault(oom: int = 0, hang_s: float = 0.0):
        if not s.fault_injection:
            raise HTTPException(403, "fault injection disabled")
        eng = engine_or_503()
        eng.fault_oom += oom
        eng.fault_hang_s = hang_s
        return {"fault_oom": eng.fault_oom, "fault_hang_s": hang_s}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def main():
    import uvicorn

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8000)),
                timeout_graceful_shutdown=int(os.environ.get("GRACEFUL_SHUTDOWN_S", 60)), log_level="warning")


if __name__ == "__main__":
    main()
