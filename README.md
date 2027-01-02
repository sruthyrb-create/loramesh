# loramesh: an elastic, fault-tolerant multi-LoRA serving mesh

One shared transformer base model per GPU, many LoRA adapters swapped **per request inside the same batch**,
an adapter-aware gateway that keeps each adapter on a "home" pod, and Kubernetes autoscaling on queue depth,
time-to-first-token and GPU utilization, with graceful drain and OOM recovery. It's packaged as a Helm chart and
deployed with Terraform and Argo CD (GitOps). Isolated, auto-expiring demo environments run on vCluster.

```
client ──► gateway (rendezvous hash + bounded load + P2C, retries) ──► worker pods (1 GPU each)
                       ▲ GET /state every 1 s                              │  engine thread: continuous batching,
                       │                                                   │  slot KV cache, multi-LoRA forward
           Prometheus ◄── /metrics, DCGM ◄─────────────────────────────────┘
               ▲
             KEDA ──► HPA ──► replicas            preStop drain ─► SIGTERM   ·   liveness ─► restart on OOM storm/hang

platform:  terraform apply ─► kind cluster + Prometheus + KEDA + metrics-server + Argo CD
           git push ─► Argo CD ─► Helm chart ─► cluster (auto-sync, self-heal)
           demo_env.sh create <user> ─► vCluster per user (quota + expiry) ─► reaper CronJob deletes expired ones
```

**Start here:** [docs/00-overview.md](docs/00-overview.md). Thirteen guides (00–12) explain each stage: what happens, how the APIs connect, and the math.
**Operating it:** [docs/runbook.md](docs/runbook.md) has the health check, every failure hit during the build with its fix, and routine procedures.
**Lessons learned:** [docs/interview-prep.md](docs/interview-prep.md) covers 39 real breaks and fixes, each with symptom, evidence, cause, fix and lesson.

## Quickstart (CPU, about 5 minutes, no GPU or cluster needed)
```bash
pip install torch       # or the CUDA build for your GPU (see docs/09)
make install            # transformers, peft, fastapi, ...
make artifacts          # pretrain a tiny Llama (0.8M params) + train 3 PEFT adapters: shout, pirate, count
make test               # 23 tests (5 GPU tests skip without a GPU): logit-exact vs Hugging Face & PEFT, KV cache, batching, LRU, OOM, routing
make local              # 2 workers + gateway on :8080
curl -s localhost:8080/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"the cat sat on the mat.","max_tokens":24,"temperature":0,"adapter":"pirate"}'
make loadtest
```

**On a laptop GPU (e.g. RTX 50-series, 8 GB, WSL2):** see [docs/09](docs/09-running-on-your-laptop.md). Run `bash scripts/setup_wsl.sh` and use the `configs/laptop-*.env` presets.

## Platform quickstart (local Kubernetes, about 10 minutes)
Needs Docker, kind, kubectl, helm, terraform and the vcluster CLI.
```bash
docker build -f docker/Dockerfile.cpu-demo -t loramesh-worker-cpu:dev .
docker build -f docker/Dockerfile.gateway  -t loramesh-gateway:dev .
cd deploy/terraform && terraform init && terraform apply && cd ../..   # cluster + add-ons + Argo CD + the app
kubectl -n argocd get applications                                     # loramesh: Synced Healthy
bash scripts/demo_env.sh setup                                         # expiry reaper
bash scripts/demo_env.sh create alice 30                               # isolated virtual cluster for 30 min
bash scripts/demo_env.sh test alice
```

## What's in the repo
| Path | Stage | Guide |
|---|---|---|
| `loramesh/model.py` · `lora.py` · `loader.py` | Llama from scratch (RMSNorm, RoPE, GQA, SwiGLU, SDPA) + multi-LoRA layer + streaming HF/PEFT loading | [01](docs/01-transformer-and-lora-math.md) |
| `loramesh/quant.py` | int8 per-channel, NF4 (bitsandbytes) | [02](docs/02-quantization-and-gpu-kernels.md) |
| `loramesh/engine.py` · `adapters.py` | continuous batching, KV cache, sampling, 3-tier adapter LRU, OOM recovery, VRAM preflight | [03](docs/03-engine-kv-cache-and-batching.md) |
| `loramesh/worker.py` · `metrics.py` · `drain.py` | FastAPI worker: SSE, cancellation, backpressure, Prometheus, probes, drain | [04](docs/04-worker-api.md) |
| `loramesh/router.py` · `gateway.py` | adapter-aware routing + streaming proxy with retries | [05](docs/05-gateway-routing.md) |
| `docker/` · `deploy/k8s/` · `deploy/cluster/` | images, Kustomize manifests (reference), GPU Operator / Prometheus / KEDA | [06](docs/06-kubernetes-autoscaling.md) |
| `scripts/loadtest.py` | open-loop Poisson/Zipf load generator | [07](docs/07-load-testing-and-benchmarks.md) |
| `scripts/verify_against_hf.py` · `train_lora.py` · `eval_adapters.py` | real-GPU validation, adapter training and scoring | [08](docs/08-gpu-runbook-and-next-steps.md) · [09](docs/09-running-on-your-laptop.md) |
| `deploy/helm/loramesh/` | Helm chart (kind and GPU values, PDB, KEDA ScaledObject, ServiceMonitors, helm test) | [10](docs/10-helm-chart.md) |
| `deploy/terraform/` | kind cluster + add-ons + Argo CD Application, one `terraform apply` | [11](docs/11-terraform-and-argocd.md) |
| `scripts/demo_env.sh` · `deploy/vcluster/` | per-user virtual clusters, ResourceQuota, expiry reaper CronJob | [12](docs/12-vcluster-demo-environments.md) |

## Verified results

**CPU sandbox, tiny model**
* **Correctness:** our model's logits match Hugging Face's `LlamaForCausalLM` (< 1e-4). One batch with rows `[base, shout, pirate, count]` matches the PEFT library running each adapter alone.
* **Routing:** 96% of adapter requests went to a pod where the adapter was already loaded; 0 adapter evictions.
* **Resilience:** drain mid-load 95/95 OK; `kill -9` a worker mid-load 92/93 OK; injected OOM sheds exactly one request; a 35 s hang trips liveness.
* **Scaling:** throughput rose 6.9× (183 → 1,254 tok/s) from batching on the same hardware; the p99 TTFT knee sits at ~35 rps.

**Laptop GPU (RTX 5050 8 GB, WSL2, SmolLM2-360M bf16)**
* 23/23 tests pass, including 5 GPU tests.
* TTFT: cold 1,902 ms → warm 108 ms.
* 4 rps load test: 79/79 OK, TTFT p50 62 ms, 150 tok/s total.
* **Real adapters** (rank 16, 0.9% of parameters), trained on the laptop and served from one base model, scored on 50 unseen prompts each:
  * text-to-SQL: 0% → **100%**
  * JSON extraction: 32% → **46%** (with longer training)

**Kubernetes (kind, 3 nodes)**
* **Drain:** 1 replica → 38% errors during a rollout; 2 replicas → 130/130 OK.
* **Autoscaling:** KEDA went 2 → 3 → 2 replicas on queue depth.
* **In-cluster load:** 683/683 OK at 789 tok/s.
* **OOM fault test:** the pod recovered in ~45 s; 369/372 OK (only the 3 injected failures were lost).
* **GitOps:** a git push changed config and workers rolled within 30 s. A manual edit was reverted by Argo CD self-heal within 20 s.
* **vCluster:** an isolated environment is ready in ~3 min and reserves ~1.6 GB of memory. An expired environment was deleted by the reaper in a 4 s job.

Not yet measured: multi-GPU nodes and larger models (Llama 3.x 1B–8B presets are in `configs/`). See [docs/08](docs/08-gpu-runbook-and-next-steps.md).
