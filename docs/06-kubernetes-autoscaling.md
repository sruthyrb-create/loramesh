# 06 · Stage 5: Kubernetes (GPU scheduling, probes, graceful drain, KEDA autoscaling)

**Files:** `docker/`, `deploy/k8s/base/{worker,gateway,autoscaling}.yaml`, `deploy/k8s/overlays/{gpu,kind-cpu}`,
`deploy/cluster/install-addons.sh`, `scripts/local_autoscaler.py`
**Validated:** both overlays render with kustomize and pass `kubeconform -strict` (Kubernetes 1.30 schemas plus the KEDA and Prometheus-Operator CRD schemas): 12/12 and 11/11 resources valid.

---

## 1. Cluster layout

```
CPU node pool:  gateway pods · Prometheus/Grafana · KEDA · (control plane add-ons)
GPU node pool:  worker pods (1 GPU each) · GPU Operator DaemonSets · dcgm-exporter
                taint nvidia.com/gpu=present:NoSchedule  → only pods that tolerate it land here
```
Commands: `deploy/cluster/gke-gpu-nodepool.sh` (or the eksctl line in it) → `bash deploy/cluster/install-addons.sh gpu` →
`kubectl apply -k deploy/k8s/overlays/gpu`.

## 2. How a pod gets a GPU (the NVIDIA GPU Operator)

The operator installs one DaemonSet per job on every GPU node:

| Component | What it does |
|---|---|
| **Driver** | Kernel module + user libs on the host (skip with `driver.enabled=false` if the cloud image has it) |
| **Container toolkit** | Hooks the container runtime so containers get `/dev/nvidia*` and driver libs mounted |
| **Device plugin** | Speaks the kubelet *device plugin* gRPC API: advertises `nvidia.com/gpu: N` as allocatable and, on `Allocate`, tells the runtime which GPU to expose (`NVIDIA_VISIBLE_DEVICES`) |
| **GPU Feature Discovery** | Node labels: `nvidia.com/gpu.present`, `gpu.product`, `gpu.memory`, compute capability. Our `nodeSelector` uses `gpu.present` |
| **DCGM + dcgm-exporter** | GPU telemetry as Prometheus metrics (`DCGM_FI_DEV_GPU_UTIL`, `DCGM_FI_DEV_FB_USED`, …), labelled with the pod using the GPU |

Flow: pod spec `resources.limits: {nvidia.com/gpu: 1}` → scheduler finds a node with allocatable GPU → kubelet calls the
device plugin → container starts with that GPU visible. GPUs are **integer, non-overcommittable** extended resources: no
`0.5` GPU (sharing needs MIG or time-slicing), and requests must equal limits.

The CUDA *driver* comes from the node. The *image* only carries the CUDA runtime + torch (`pytorch/pytorch:…-cuda12.4…`),
which must be ≤ the driver's supported CUDA version.

## 3. The worker Deployment, line by line (`base/worker.yaml`)

| Setting | Why |
|---|---|
| `strategy: maxSurge 1, maxUnavailable 0` | A rollout adds a new pod before removing an old one, so capacity never dips. It needs one spare GPU during rollouts |
| `nodeSelector` + `tolerations` | Land on (and only on) GPU nodes |
| `requests/limits nvidia.com/gpu: 1`, memory 24–32 Gi | One replica per GPU; host RAM for staging weights during NF4 quantization |
| `envFrom: configMap` | Model, quantization, slots, batch size: all knobs in one ConfigMap (overlays patch it) |
| `POD_NAME` from the downward API | Stable identity in `/state`, used by the gateway's rendezvous hash and in `X-Served-By` |
| `HF_TOKEN` from a Secret (optional) | Llama 3 is gated on the Hub |
| `startupProbe` 90 × 10 s | Up to 15 min for download + load before liveness starts judging |
| `readinessProbe /readyz` | Out of rotation while loading / draining / unhealthy |
| `livenessProbe /healthz` 3 × 10 s | Restart on OOM storm or wedged engine (guide 04 §6) |
| `preStop: python -m loramesh.drain --timeout 150` | Finish streams before SIGTERM (§4) |
| `terminationGracePeriodSeconds: 200` | Must exceed preStop (3 + 150) + uvicorn graceful shutdown (30) |
| `/dev/shm` as a memory `emptyDir` | PyTorch uses shared memory; the container default (64 MiB) is too small |
| adapters `PVC ReadOnlyMany` | One adapter library mounted by every replica (EFS / Filestore / NFS) |
| model-cache `emptyDir` | Per-pod HF download cache (see §7 for cold-start mitigation) |

Plus a **headless Service** (`clusterIP: None`, the gateway's discovery DNS and the Prometheus scrape target) and a
**PodDisruptionBudget** `minAvailable: 1`. Note: a PDB only limits *voluntary evictions* (node drains, upgrades). It does
**not** stop the HPA from scaling down.

## 4. Graceful drain: the termination timeline

When a pod is deleted (scale-down, rollout, node drain), two things start **in parallel**:

```
t=0   pod → Terminating
      ├─ (A) endpoints controller removes the pod from the Service  ── propagates to DNS / kube-proxy over ~seconds
      └─ (B) kubelet runs preStop: loramesh.drain
              POST /admin/drain → draining=true → /readyz 503, new requests 503 (gateway retries elsewhere)
              sleep 3 s (settle: gateway's next /state poll sees draining=true)
              poll /admin/drain until inflight == 0     (≤150 s; queued + running requests FINISH)
t=preStop done → SIGTERM → uvicorn stops accepting, waits for open connections (≤30 s) → lifespan: engine.stop()
t=200 s → SIGKILL if anything is still alive
```
The race between (A) and the process exiting is why "just handle SIGTERM" isn't enough: requests can still arrive
for a few seconds after termination starts. Draining at the application level closes that gap.
**Measured locally:** drain under load gave 95/95 OK, and the autoscaler's scale-down gave 0 errors (§8).

## 5. Metrics pipeline

```
worker /metrics ─┐
gateway /metrics ├─ ServiceMonitor (CRD) ─► Prometheus Operator writes scrape config ─► Prometheus (5 s scrape)
dcgm-exporter ───┘                                                                         ▲
                                                 KEDA ── PromQL every pollingInterval ─────┘
                                                  └─► KEDA metrics API (external.metrics.k8s.io) ─► HPA (every 15 s) ─► replicas
```
Prometheus adds `namespace` and `pod` target labels to every series, which is why our queries filter `{namespace="loramesh"}`.
For DCGM series the exporter's own `namespace`/`pod` labels (the *workload* using the GPU) collide with the target
labels and get renamed `exported_namespace` / `exported_pod`. Check with `DCGM_FI_DEV_GPU_UTIL` in the Prometheus UI.

## 6. Autoscaling math (KEDA → HPA)

KEDA creates and manages an HPA (`keda-hpa-loramesh-worker`). For **each trigger** the HPA computes a desired replica
count, then takes the **max**:

* **`AverageValue`** (KEDA's default; our in-flight trigger): the query returns a cluster total $M$ and the threshold $t$ is per replica:
  $$\text{desired} = \left\lceil \frac{M}{t} \right\rceil$$
* **`Value`** (our TTFT and GPU triggers): the query returns one number $m$ meant to stay near target $t$:
  $$\text{desired} = \left\lceil \text{current} \times \frac{m}{t} \right\rceil$$
* **Tolerance:** if the ratio is within ±10% of 1.0, nothing changes (anti-jitter).
* **Behavior:** scale-up has a 0 s stabilization window and up to +2 pods/min. Scale-down uses the **highest recommendation from the
  last 300 s** and at most −1 pod per 2 min. Asymmetric on purpose: under-provisioning hurts users, over-provisioning only costs money,
  and new GPU pods take minutes to appear.

### Why these three signals (and not CPU/memory)
| Signal | Role | Why |
|---|---|---|
| in-flight per replica (`queue + running`, target 6) | **primary** | Directly measures demand vs capacity, and moves *before* latency degrades |
| p95 TTFT (`Value`, target 1.0 s) | **SLO guard** | Catches cases the count misses (long prompts, slow adapters) |
| GPU util (`DCGM_FI_DEV_GPU_UTIL`, target 80%) | **saturation guard** | Hardware view. Caveat: it's "% of time *any* kernel ran", so it reads ~100% even at batch size 1. It's never the only signal |
| CPU / memory | ✗ | A GPU-bound process uses little CPU, and memory is preallocated (KV cache), so both are flat whatever the load |

### Choosing the threshold with Little's law
$$L = \lambda W$$
(average items in system = arrival rate × time in system). If a replica runs up to `MAX_BATCH = 16` requests at once and a
typical request lasts $W = 4$ s (100 tokens at 25 tok/s), its sustainable arrival rate is about $\lambda_{max} = 16/4 = 4$ req/s.
Targeting $L = 6$ in-flight per replica means scaling out at ~1.5 req/s per replica, which leaves headroom for the minutes a new GPU node
needs. Raise the target for cost efficiency, lower it for latency. In guide 07, our CPU pair stayed flat up to 20 rps and bent at
35 rps; that knee is what the threshold must sit below.

## 7. Cold starts (the real cost of elasticity)

New replica time ≈ node provisioning (Cluster Autoscaler / Karpenter, 1–5 min) + image pull (multi-GB CUDA image) +
weight download (~16 GB) + load/quantize. Mitigations: keep `minReplicaCount ≥ 1`; cache weights on node-local NVMe or a pre-populated
PVC / volume snapshot; pre-pull images with a DaemonSet; scale up early (threshold below the knee), down late. Scale-to-zero
(`minReplicaCount: 0` + `activationThreshold`) saves money but makes the first request wait for all of the above.

## 8. Watching it work without a cluster: `scripts/local_autoscaler.py`

The same formula (`ceil(inflight / target)`, instant up, max-over-window down, drain before removal) applied to local
worker processes. Run: gateway + `local_autoscaler.py --min 1 --max 3 --target 4 --down-window 20`, then load at 2 → 45 → 2 rps:

```
    t inflight  raw desired replicas
   24        0    1       1        1
   27       72    3       3        1      ← burst arrives
      + scale up   -> 2 replicas
      + scale up   -> 3 replicas
   42      205    3       3        3
   63        0    1       3        3      ← load gone, but the 20 s scale-down window holds
   81        0    1       1        3
      - scale down -> 2 replicas (drained)
      - scale down -> 1 replicas (drained)
```
The quiet phases were 28/28 and **51/51 OK**, including requests served by the replicas that were then drained and removed.
**Honest caveat:** the 45 rps burst still produced 503s, because in this sandbox all "replicas" share the same 2 CPU cores, so more
replicas add no compute. On a cluster each replica brings its own GPU. The demo shows the **control loop**, not capacity.

## 9. Laptop cluster with kind (CPU overlay)
```bash
kind create cluster --name loramesh --config deploy/cluster/kind.yaml
bash deploy/cluster/install-addons.sh cpu                       # Prometheus + KEDA, no GPU Operator
docker build -f docker/Dockerfile.cpu-demo -t loramesh-worker-cpu:dev .   # bakes tiny model + adapters (~5 min)
docker build -f docker/Dockerfile.gateway  -t loramesh-gateway:dev .
kind load docker-image loramesh-worker-cpu:dev loramesh-gateway:dev --name loramesh
kubectl apply -k deploy/k8s/overlays/kind-cpu
kubectl -n loramesh port-forward svc/loramesh-gateway 8080:80 &
python scripts/loadtest.py --url http://127.0.0.1:8080 --rps 20 --duration 120
kubectl -n loramesh get hpa,scaledobject -w                     # watch replicas follow the load
```
The overlay removes GPU requirements, uses the baked-in model, drops the GPU trigger, and enables fault injection.

**Failure drills:** `kubectl delete pod <worker>` (graceful drain), `kubectl drain <node>` (PDB keeps one replica),
`curl -XPOST localhost:8001/admin/fault?oom=3` via port-forward (liveness → restart, watch `RESTARTS`).

## 10. Exercises
1. Add a fourth trigger on `rate(loramesh_adapter_evictions_total[2m])`. When would scaling out on cache thrash be the right call?
2. Write a Karpenter `NodePool` for `g6.xlarge` (L4) with consolidation, and measure node-to-ready time.
3. Replace the model `emptyDir` with a pre-populated `ReadOnlyMany` PVC and measure the startup-time change.
