# 00 · Overview: what we are building and how the pieces talk

## The problem in one paragraph

Say you need 20 task-specific versions of Llama 3 8B (support bot, SQL writer, summarizer…).
Fine-tuning 20 full copies means 20 × ~15 GiB of weights, and 20 GPUs sitting mostly idle.
**LoRA** fine-tuning changes the picture: each task adds only a tiny low-rank correction (~26 MiB at rank 16)
on top of *one shared frozen base model*. So the production pattern is:

> one base model per GPU · many adapters in a small GPU-resident cache · each request picks its adapter ·
> a router keeps requests for the same adapter on the same pod · the number of pods follows the load.

That is this project: **an elastic, fault-tolerant, multi-LoRA serving mesh.**

## Architecture

```mermaid
flowchart LR
    C[Clients<br/>POST /v1/completions<br/>adapter=pirate] --> G1
    subgraph K8s cluster
      subgraph gw [Gateway Deployment - CPU, HPA on CPU]
        G1[gateway pod]:::g
      end
      subgraph wk [Worker Deployment - 1 GPU per pod, KEDA-scaled]
        W1[worker-1<br/>base model + slots: pirate, shout]:::w
        W2[worker-2<br/>base model + slots: count]:::w
      end
      G1 -- "DNS: headless Service<br/>(ready pods only)" --> W1 & W2
      G1 -- "GET /state every 1s" --> W1 & W2
      P[(Prometheus)] -- "scrape /metrics" --> W1 & W2
      DCGM[dcgm-exporter<br/>GPU util] --> P
      K[KEDA] -- "PromQL every 10s" --> P
      K -- "external metrics" --> HPA[HPA] -- "replicas" --> wk
      AD[(Adapter PVC<br/>PEFT dirs)] -.-> W1 & W2
    end
    classDef g fill:#e8f0fe; classDef w fill:#e6f4ea;
```

## The life of one request

| Step | Where | What happens | Code |
|---|---|---|---|
| 1 | client → gateway | `POST /v1/completions {"prompt":..., "adapter":"pirate", "stream":true}` | `gateway.py: completions` |
| 2 | gateway | Picks a pod: warm pod (adapter already in a GPU slot) → rendezvous-hash "home" pod → least loaded, all under a load cap | `router.py: choose` |
| 3 | gateway → worker | Forwards the raw body; on connect error / 503 / 429 **before any bytes** it retries the next pod | `gateway.py` retry loop |
| 4 | worker (async thread) | Validates, tokenizes, builds a `GenRequest`, puts it in the engine queue (or 429 if full) | `worker.py: completions` |
| 5 | engine (GPU thread) | **Admit**: takes a KV-cache slot + an adapter slot (loading from disk/RAM, evicting LRU) → **prefill** the prompt | `engine.py: _admit, _prefill` |
| 6 | engine | **Decode** loop: one batched forward for *all* running requests per step; each row uses its own adapter | `engine.py: _decode_step`, `lora.py` |
| 7 | engine → worker → client | Each token is pushed thread-safely onto an asyncio queue → SSE `data: {...}` chunk → proxied by gateway | `worker.py: sse`, `gateway.py: body_iter` |
| 8 | engine | On EOS / max tokens: free KV slot, unpin adapter, record TTFT/latency metrics | `engine.py: _finish` |
| 9 | Prometheus → KEDA → HPA | Queue depth, p95 TTFT, GPU util → desired replica count → new GPU pods (or drained removal) | `deploy/k8s/base/autoscaling.yaml` |

## How the APIs connect (every interface in the system)

| From → To | Protocol | Endpoint | Purpose |
|---|---|---|---|
| Client → Gateway | HTTP/1.1 JSON, SSE | `POST /v1/completions` | OpenAI-style completion; adapter via `adapter`, `model` or `X-Adapter` header |
| Gateway → Worker | HTTP | `GET /state` | Pod readiness, draining flag, queue depth, running count, resident adapters |
| Gateway → Worker | HTTP streaming | `POST /v1/completions` | The proxied request, bytes streamed back unchanged |
| Gateway → DNS | DNS A records | `loramesh-worker-headless.loramesh.svc.cluster.local` | Service discovery (one IP per *ready* pod) |
| Kubelet → Worker | HTTP | `/healthz`, `/readyz` | Liveness (restart if wedged) / readiness (route or not) / startup |
| Kubelet → Worker | exec | `python -m loramesh.drain` | `preStop` hook: drain before SIGTERM |
| Prometheus → Worker/Gateway | HTTP | `/metrics` | Text exposition format, scraped every 5 s |
| KEDA → Prometheus | HTTP | `/api/v1/query` | PromQL for each trigger |
| HPA → KEDA metrics server | k8s external metrics API | `external.metrics.k8s.io` | KEDA presents query results as HPA metrics |
| Engine thread → asyncio loop | in-process | `loop.call_soon_threadsafe(queue.put_nowait, ev)` | Bridge from the GPU thread to the web server |

## Learning path (read in order)

| Guide | Stage | You will understand |
|---|---|---|
| [01 Transformer & LoRA math](01-transformer-and-lora-math.md) | 1 | RMSNorm, RoPE, GQA attention, SwiGLU, logits; LoRA's low-rank update; multi-LoRA batching |
| [02 Quantization & GPU kernels](02-quantization-and-gpu-kernels.md) | 1b | Memory budgets, int8/NF4/AWQ/FP8, FlashAttention and SDPA, the decode roofline |
| [03 Engine: KV cache, continuous batching, adapters](03-engine-kv-cache-and-batching.md) | 2 | Prefill vs decode, KV-cache sizing, scheduling, sampling, adapter LRU, OOM recovery |
| [04 Worker API](04-worker-api.md) | 3 | FastAPI + threads, SSE streaming, cancellation, metrics, probes, drain |
| [05 Gateway routing](05-gateway-routing.md) | 4 | Rendezvous hashing, bounded-load hashing, power-of-two-choices, retries |
| [06 Kubernetes & autoscaling](06-kubernetes-autoscaling.md) | 5 | GPU Operator, device plugin, probes, preStop timeline, KEDA/HPA math, Little's law |
| [07 Load testing & benchmarks](07-load-testing-and-benchmarks.md) | 6 | Open-loop testing, Poisson/Zipf, percentiles, the queueing knee, our measured results |
| [08 Real GPU runbook & next steps](08-gpu-runbook-and-next-steps.md) | — | Running Llama 3 8B on T4/L4, vLLM comparison, extensions, resume bullets |
| [09 Running on your laptop](09-running-on-your-laptop.md) | — | RTX 5050 8 GB + WSL2 setup, which models fit, efficiency tips |

## Two modes, same code

| | CPU demo (laptop, CI) | GPU production |
|---|---|---|
| Model | `artifacts/tiny-llama` (0.8M params, byte tokenizer, pretrained on a synthetic corpus) | `meta-llama/Meta-Llama-3-8B` (or Mistral-7B) |
| Adapters | `shout`, `pirate`, `count`, trained with PEFT in ~1 min each | your PEFT adapters on a shared volume |
| Quantization | none / int8 | NF4 (T4) or bf16 (L4/A10G) |
| Orchestration | `scripts/run_local.sh`, `scripts/local_autoscaler.py`, or kind | EKS/GKE + GPU Operator + Prometheus + KEDA |

The tiny model is a real Llama-architecture checkpoint in Hugging Face format, so the loader, LoRA math,
engine, API and routing logic are exactly the code paths the 8B model uses. Only the size differs.
