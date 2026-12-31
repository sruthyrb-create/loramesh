# loramesh: an elastic, fault-tolerant multi-LoRA serving mesh

One shared transformer base model per GPU, many LoRA adapters swapped **per request inside the same batch**,
an adapter-aware gateway that keeps each adapter on a "home" pod, and Kubernetes autoscaling on queue depth,
time-to-first-token and GPU utilization, with graceful drain and OOM recovery.

```
client ──► gateway (rendezvous hash + bounded load + P2C, retries) ──► worker pods (1 GPU each)
                       ▲ GET /state every 1 s                              │  engine thread: continuous batching,
                       │                                                   │  slot KV cache, multi-LoRA forward
           Prometheus ◄── /metrics, DCGM ◄─────────────────────────────────┘
               ▲
             KEDA ──► HPA ──► replicas            preStop drain ─► SIGTERM   ·   liveness ─► restart on OOM storm/hang
```

**Start here:** [docs/00-overview.md](docs/00-overview.md). Eight guides explain each stage: what happens, how the APIs connect, and the math.

**On a laptop GPU (e.g. RTX 50-series, 8 GB, WSL2):** see [docs/09-running-on-your-laptop.md](docs/09-running-on-your-laptop.md). Run `bash scripts/setup_wsl.sh` and use the `configs/laptop-*.env` presets.

## Quickstart (CPU, about 5 minutes, no GPU or cluster needed)
```bash
pip install torch       # or the CUDA build for your GPU (see docs/09)
make install            # transformers, peft, fastapi, ...
make artifacts          # pretrain a tiny Llama (0.8M params) + train 3 PEFT adapters: shout, pirate, count
make test               # 18 tests: logit-exact vs Hugging Face & PEFT, KV cache, batching, LRU, OOM, routing
make local              # 2 workers + gateway on :8080
curl -s localhost:8080/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"the cat sat on the mat.","max_tokens":24,"temperature":0,"adapter":"pirate"}'
make loadtest
```

## What's in the repo
| Path | Stage | Guide |
|---|---|---|
| `loramesh/model.py` · `lora.py` · `loader.py` | Llama from scratch (RMSNorm, RoPE, GQA, SwiGLU, SDPA) + multi-LoRA layer + HF/PEFT loading | [01](docs/01-transformer-and-lora-math.md) |
| `loramesh/quant.py` | int8 per-channel, NF4 (bitsandbytes) | [02](docs/02-quantization-and-gpu-kernels.md) |
| `loramesh/engine.py` · `adapters.py` | continuous batching, KV cache, sampling, 3-tier adapter LRU, OOM recovery | [03](docs/03-engine-kv-cache-and-batching.md) |
| `loramesh/worker.py` · `metrics.py` · `drain.py` | FastAPI worker: SSE, cancellation, backpressure, Prometheus, probes, drain | [04](docs/04-worker-api.md) |
| `loramesh/router.py` · `gateway.py` | adapter-aware routing + streaming proxy with retries | [05](docs/05-gateway-routing.md) |
| `docker/` · `deploy/` · `scripts/local_autoscaler.py` | images, K8s manifests (GPU + kind overlays), GPU Operator / Prometheus / KEDA | [06](docs/06-kubernetes-autoscaling.md) |
| `scripts/loadtest.py` | open-loop Poisson/Zipf load generator | [07](docs/07-load-testing-and-benchmarks.md) |
| `scripts/verify_against_hf.py` · `train_lora.py` | real-GPU validation, adapter training | [08](docs/08-gpu-runbook-and-next-steps.md) |

## Verified results (CPU sandbox, tiny model)
* **Correctness:** our model's logits match Hugging Face's `LlamaForCausalLM` (< 1e-4). One batch with rows `[base, shout, pirate, count]` matches the PEFT library running each adapter alone.
* **One base, four behaviours, one forward pass:** ` the cat ran to the mat.` · ` THE ROBOT SAT…` · ` arr matey!…` · ` 1 2 3 4 5.…`
* **Routing:** 96% of adapter requests went to a pod where the adapter was already loaded; 0 adapter evictions.
* **Resilience:** drain mid-load 95/95 OK; `kill -9` a worker mid-load 92/93 OK; injected OOM sheds exactly one request; a 35 s hang trips liveness.
* **Scaling:** throughput rose 6.9× (183 → 1,254 tok/s) from batching on the same hardware; the p99 TTFT knee sits at ~35 rps; the local autoscaler goes 1 → 3 → 1 replicas with drained scale-down.
* **Manifests:** both kustomize overlays pass `kubeconform -strict`, including the KEDA and ServiceMonitor CRD schemas.

Not yet measured: anything on a real GPU. See [docs/08](docs/08-gpu-runbook-and-next-steps.md) for the experiment plan.
