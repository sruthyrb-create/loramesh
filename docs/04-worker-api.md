# 04 · Stage 3: The worker API (HTTP, streaming, metrics, health probes, drain)

**Code:** `loramesh/worker.py`, `loramesh/metrics.py`, `loramesh/drain.py`
**Run:** `MODEL=artifacts/tiny-llama ADAPTER_DIR=artifacts/adapters LORA_TARGETS=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj PORT=8001 python -m loramesh.worker`

---

## 1. Architecture of one worker process

```
 uvicorn (ASGI server) ── asyncio event loop ── FastAPI routes ──┐
                                                                  │ submit(GenRequest)      (thread-safe)
                                                                  ▼
                                         engine thread: admit → prefill → decode → emit(TokenEvent)
                                                                  │ loop.call_soon_threadsafe(queue.put_nowait, ev)
 SSE generator  ◄── await queue.get() ◄───────────────────────────┘
```
* **Lifespan:** at startup we schedule `asyncio.to_thread(w.load)` and **yield immediately**, so the HTTP server answers
  probes while a multi-minute model load runs. `/readyz` returns 503 "loading" until the engine exists.
* **Thread bridge:** asyncio objects are not thread-safe. The engine thread never touches the asyncio queue directly.
  It schedules `put_nowait` onto the event loop with `call_soon_threadsafe`.

## 2. Endpoints

| Method / path | Purpose | Success | Errors |
|---|---|---|---|
| `POST /v1/completions` | Generate (JSON or SSE stream) | 200 | 400 bad input · 404 unknown adapter · 429 queue full · 503 not ready / draining / OOM-shed |
| `GET /v1/adapters` | `{available, resident, slots}` | 200 | 503 |
| `POST /v1/adapters/{name}/load` | Pre-warm into a GPU slot | 200 | 404 · 409 all slots pinned |
| `GET /state` | Load report for the gateway | 200 always | |
| `GET /healthz` | Liveness | 200 | 500 |
| `GET /readyz` | Readiness (and startup) | 200 | 503 |
| `POST/GET /admin/drain` | Start draining / check in-flight count | 200 | |
| `POST /admin/fault?oom=N&hang_s=S` | Fault injection (if enabled) | 200 | 403 |
| `GET /metrics` | Prometheus text format | 200 | |

**Request body** (OpenAI-compatible subset):
```json
{"prompt": "the cat sat on the mat.", "max_tokens": 24, "temperature": 0, "top_p": 0.95,
 "stream": false, "adapter": "pirate"}
```
Adapter selection order: `adapter` field → `X-Adapter` header → `model` field if it names an adapter (so OpenAI SDKs
work with `model="pirate"`) → base model.

**Real response** (captured from our run):
```json
{"id":"134e4f4d6561","object":"text_completion","model":"pirate",
 "choices":[{"index":0,"text":" arr matey! the robot sa","finish_reason":"length"}],
 "usage":{"prompt_tokens":24,"completion_tokens":24,"ttft_ms":16.74}}
```

## 3. Streaming with Server-Sent Events (SSE)

With `"stream": true` the response is `text/event-stream`. Each token is one event:
```
data: {"id": "a014cf27b884", "object": "text_completion", "model": "count", "choices": [{"index": 0, "text": "1", "finish_reason": null}]}

data: {... "finish_reason": "length"}], "usage": {...}}

data: [DONE]
```
* **Why SSE:** it's plain HTTP, one direction (server → client), works through load balancers and proxies, and is what the OpenAI API uses.
  WebSockets add bidirectional complexity we don't need.
* **Cancellation:** if the client disconnects, Starlette cancels our generator, and its `finally:` calls `engine.cancel(req)`.
  The engine drops the row on its next iteration and frees the KV and adapter slots. Without this, abandoned requests keep burning
  GPU time until `max_tokens`. Verified live: a 900-token request cut at 0.5 s shows up as `requests_total{status="cancelled"} 1`.

## 4. Backpressure: 429 vs 503

* **429 Too Many Requests** (+ `Retry-After: 1`): the queue holds `MAX_QUEUE` requests. Bounded queues keep latency bounded:
  an unbounded queue just converts overload into multi-minute waits and memory growth.
* **503 Service Unavailable:** this *pod* can't serve right now (loading, draining, OOM-shed). The gateway treats both
  as "try another pod" (guide 05).

## 5. Prometheus metrics (`metrics.py`)

Prometheus **pulls**: every 5 s it GETs `/metrics` from each pod. Three metric types:
* **Counter:** only goes up (`loramesh_generated_tokens_total`). Use `rate(x[1m])` for per-second values.
* **Gauge:** current value (`loramesh_queue_depth`, `loramesh_running_requests`, `loramesh_kv_slots_free`).
* **Histogram:** counts observations into cumulative buckets `le="0.1"`, `le="0.25"`, … plus `_sum` and `_count`.

| Metric | Type | Use |
|---|---|---|
| `loramesh_queue_depth`, `loramesh_running_requests` | gauge | autoscaling signal (in-flight work) |
| `loramesh_ttft_seconds{adapter}` | histogram | latency SLO + autoscaling |
| `loramesh_inter_token_latency_seconds` | histogram | streaming smoothness |
| `loramesh_request_seconds{adapter}` | histogram | end-to-end latency |
| `loramesh_decode_batch_size` | histogram | how well batching works |
| `loramesh_generated_tokens_total{adapter}`, `loramesh_prompt_tokens_total` | counter | throughput, cost per adapter |
| `loramesh_requests_total{adapter,status}` | counter | error rate (stop / length / cancelled / error) |
| `loramesh_adapter_loads_total{source}`, `loramesh_adapter_evictions_total` | counter | cache thrashing detector |
| `loramesh_oom_events_total`, `loramesh_gpu_memory_bytes{kind}` | counter / gauge | memory health |

**How `histogram_quantile(0.95, …)` works:** find the bucket where the cumulative count crosses $0.95\times$total, then
interpolate linearly inside it:
$$\hat q = \ell + (u-\ell)\cdot\frac{0.95N - c_{<\ell}}{c_{[\ell,u)}}$$
So the precision is limited by bucket edges. That's why our TTFT buckets are dense between 10 ms and 1 s, where the SLO lives.

Useful queries:
```promql
sum(rate(loramesh_generated_tokens_total[1m]))                                   # cluster tokens/s
histogram_quantile(0.95, sum by (le) (rate(loramesh_ttft_seconds_bucket[2m])))   # p95 TTFT
sum by (adapter) (rate(loramesh_requests_total{status="error"}[5m]))             # errors per adapter
rate(loramesh_adapter_evictions_total[5m])                                       # thrashing?
```

## 6. Health probes: three different questions

| Probe | Question | Our logic | On failure Kubernetes… |
|---|---|---|---|
| **startup** (`/readyz`, up to 15 min) | Has it finished booting? | engine exists | keeps waiting; liveness/readiness are paused until it passes |
| **readiness** (`/readyz`) | Should it receive traffic **now**? | loaded ∧ live ∧ ¬draining | removes the pod IP from Service endpoints (gateway DNS stops returning it) |
| **liveness** (`/healthz`) | Is it broken beyond self-repair? | engine thread alive ∧ healthy ∧ heartbeat < `LIVENESS_STALL_S` | **restarts the container** |

Rules we follow:
* Liveness only checks **this process**. It never checks downstream dependencies, because a database blip would otherwise restart every pod at once.
* A pod that's busy is *not* unhealthy. Overload is handled by 429s, readiness and autoscaling, never by restarts.
* Startup gets a long budget (model download and load). Liveness is strict only after startup succeeds.

## 7. Graceful drain

`POST /admin/drain` sets `draining=True`, so readiness fails, new requests get 503, and **queued and running requests continue**.
`python -m loramesh.drain` (the Kubernetes `preStop` hook) calls it, waits a few seconds so routers notice, then polls
`GET /admin/drain` until `inflight == 0` or the timeout expires. The full Kubernetes timeline is in guide 06.

## 8. Verified live (transcript summary from our CPU run)

| Scenario | Observed |
|---|---|
| Disconnect after 3 SSE events | `running` back to 0, slots freed; long request cut → `status="cancelled"` |
| Inject 1 OOM, 3 concurrent requests | HTTP `503 200 200`; `/healthz` stays 200 |
| Inject 35 s hang (threshold 30 s) | at 33 s `/healthz` → `500 "engine stalled 33s"`; after the hang → 200 |
| Drain with a 300-token request in flight | that request finished **200**; `/readyz` → 503 "draining"; new request → 503 |

## 9. Exercises
1. Add an OpenAI-compatible `POST /v1/chat/completions` that applies the tokenizer's chat template.
2. Add a per-adapter concurrency limit (e.g. at most 4 running requests for one adapter) and test it.
3. Build a Grafana panel set: tokens/s, p50/p95 TTFT, queue depth, batch size, evictions.
