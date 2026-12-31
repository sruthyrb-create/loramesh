"""
Gateway / smart ingress. Clients talk only to this; it picks a worker pod per request.

    discovery loop : who are the workers?  (static URL list, or DNS of a K8s headless Service)
    poll loop      : GET /state on each worker every POLL_INTERVAL (ready, draining, load, resident adapters)
    request path   : pick pod via router.choose -> stream the upstream response back byte-for-byte;
                     on connect error / 503 / 429 BEFORE any bytes were sent, retry the next candidate.

Run:  WORKER_URLS=http://127.0.0.1:8001,http://127.0.0.1:8002 python -m loramesh.gateway
Guide: docs/05-gateway-routing.md
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .router import WorkerView, choose

log = logging.getLogger("loramesh.gateway")

G_REQ = Counter("gateway_requests_total", "Proxied requests", ["worker", "adapter", "code"])
G_ROUTE = Counter("gateway_route_decisions_total", "Routing decisions", ["reason"])
G_RETRY = Counter("gateway_retries_total", "Upstream retries", ["cause"])
G_TTFB = Histogram("gateway_upstream_ttfb_seconds", "Gateway->worker time to response headers",
                   buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5))
G_READY = Gauge("gateway_workers_ready", "Workers currently routable")
G_INFLIGHT = Gauge("gateway_inflight_requests", "Open proxied requests")


class Gateway:
    def __init__(self):
        self.static = [u.strip().rstrip("/") for u in os.environ.get("WORKER_URLS", "").split(",") if u.strip()]
        self.dns = os.environ.get("WORKER_DNS")             # e.g. loramesh-worker-headless.loramesh.svc.cluster.local
        self.port = int(os.environ.get("WORKER_PORT", 8000))
        self.poll_s = float(os.environ.get("POLL_INTERVAL", 1.0))
        self.retries = int(os.environ.get("RETRIES", 2))
        self.eps = float(os.environ.get("BALANCE_EPS", 0.25))
        self.workers: dict = {u: WorkerView(u) for u in self.static}
        self.client: Optional[httpx.AsyncClient] = None

    async def discover(self):
        while True:
            if self.dns:
                try:
                    infos = await asyncio.get_running_loop().getaddrinfo(self.dns, self.port, type=socket.SOCK_STREAM)
                    urls = {f"http://{ai[4][0]}:{self.port}" for ai in infos}
                    for u in urls - set(self.workers):
                        self.workers[u] = WorkerView(u); log.info("discovered %s", u)
                    for u in set(self.workers) - urls:
                        if self.workers[u].local_inflight == 0:
                            del self.workers[u]; log.info("removed %s", u)
                except socket.gaierror:
                    pass   # no ready endpoints yet (headless Services only publish ready pods by default)
            await asyncio.sleep(5)

    async def poll_one(self, w: WorkerView):
        try:
            r = await self.client.get(w.url + "/state", timeout=1.0)
            d = r.json()
            w.pod, w.ready, w.draining = d.get("pod", ""), bool(d.get("ready")), bool(d.get("draining"))
            w.queue_depth, w.running = d.get("queue_depth", 0), d.get("running", 0)
            w.max_batch, w.resident = d.get("max_batch", 1), set(d.get("resident_adapters", []))
            w.failures, w.last_seen = 0, time.time()
        except Exception:  # noqa: BLE001
            w.failures += 1
            if w.failures >= 2:
                w.ready = False

    async def poll(self):
        while True:
            await asyncio.gather(*(self.poll_one(w) for w in list(self.workers.values())))
            G_READY.set(sum(w.ready and not w.draining for w in self.workers.values()))
            await asyncio.sleep(self.poll_s)


def create_app() -> FastAPI:
    gw = Gateway()

    @asynccontextmanager
    async def lifespan(app):
        gw.client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None),
                                      limits=httpx.Limits(max_connections=1000, max_keepalive_connections=200))
        tasks = [asyncio.create_task(gw.poll()), asyncio.create_task(gw.discover())]
        yield
        for t in tasks:
            t.cancel()
        await gw.client.aclose()

    app = FastAPI(title="loramesh-gateway", lifespan=lifespan)
    app.state.gw = gw

    @app.post("/v1/completions")
    async def completions(request: Request):
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return JSONResponse({"detail": "invalid JSON"}, status_code=400)
        adapter = body.get("adapter") or request.headers.get("x-adapter") or body.get("model")
        if adapter == "base":
            adapter = None
        order, reason = choose(list(gw.workers.values()), adapter, gw.eps)
        G_ROUTE.labels(reason).inc()
        if not order:
            return JSONResponse({"detail": "no ready workers"}, status_code=503, headers={"Retry-After": "2"})
        fwd_headers = {"content-type": "application/json"}
        if adapter:
            fwd_headers["x-adapter"] = adapter
        label = adapter or "base"
        last = None
        for attempt, w in enumerate(order[: 1 + gw.retries]):
            if attempt:
                G_RETRY.labels(last or "unknown").inc()
            t0 = time.perf_counter()
            w.local_inflight += 1
            try:
                req = gw.client.build_request("POST", w.url + "/v1/completions", content=raw, headers=fwd_headers)
                resp = await gw.client.send(req, stream=True)
            except httpx.TransportError:
                w.local_inflight -= 1; w.failures += 1; w.ready = w.failures < 2
                last = "connect"; continue
            G_TTFB.observe(time.perf_counter() - t0)
            if resp.status_code in (429, 503):        # overloaded / draining / OOM-shed: try elsewhere
                await resp.aclose(); w.local_inflight -= 1
                if resp.status_code == 503:
                    w.ready = False                    # until the next poll says otherwise
                last = str(resp.status_code); continue
            G_REQ.labels(w.pod or w.url, label, str(resp.status_code)).inc()
            G_INFLIGHT.inc()

            async def body_iter(resp=resp, w=w):
                try:
                    async for chunk in resp.aiter_raw():
                        yield chunk
                finally:                               # also runs if the CLIENT disconnects
                    await resp.aclose()
                    w.local_inflight -= 1
                    G_INFLIGHT.dec()

            headers = {"X-Served-By": w.pod or w.url, "X-Route-Reason": reason if attempt == 0 else f"retry:{last}"}
            return StreamingResponse(body_iter(), status_code=resp.status_code, headers=headers,
                                     media_type=resp.headers.get("content-type"))
        G_REQ.labels("none", label, "503").inc()
        return JSONResponse({"detail": f"all workers failed ({last})"}, status_code=503, headers={"Retry-After": "2"})

    @app.get("/v1/adapters")
    async def adapters():
        avail = set()
        for w in gw.workers.values():
            if w.ready:
                try:
                    avail |= set((await gw.client.get(w.url + "/v1/adapters", timeout=2)).json()["available"])
                    break
                except Exception:  # noqa: BLE001
                    continue
        return {"available": sorted(avail),
                "resident_by_pod": {w.pod or w.url: sorted(w.resident) for w in gw.workers.values()}}

    @app.get("/gateway/workers")
    async def workers():
        return [w.as_dict() for w in gw.workers.values()]

    # Manual registration (used by scripts/local_autoscaler.py; in K8s, DNS discovery does this).
    @app.post("/gateway/workers")
    async def add_worker(item: dict):
        url = item["url"].rstrip("/")
        gw.workers.setdefault(url, WorkerView(url))
        return {"workers": list(gw.workers)}

    @app.delete("/gateway/workers")
    async def remove_worker(url: str):
        gw.workers.pop(url.rstrip("/"), None)
        return {"workers": list(gw.workers)}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz():
        n = sum(w.ready and not w.draining for w in gw.workers.values())
        return JSONResponse({"ready_workers": n}, status_code=200 if n else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def main():
    import uvicorn

    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(levelname)s %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), log_level="warning")


if __name__ == "__main__":
    main()
