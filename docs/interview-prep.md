# LoRAMesh: interview preparation

How to talk about this project: the pitch, the numbers, the problems hit and how each was fixed, and the
questions you're likely to get. Every claim here is something that was actually built and measured.

---

## 1. The 60-second pitch

> "Companies often need many fine-tuned versions of one LLM: a support bot, a SQL writer, a summarizer. Hosting a full
> copy of the model for each is expensive. I built a serving system where one base model serves many LoRA adapters,
> and requests for *different* adapters are processed together in a single batched GPU pass.
>
> I wrote the Llama-architecture model from scratch so I control the KV cache and the adapter injection, and I verified
> its outputs match Hugging Face and PEFT exactly. On top of that there's a continuous-batching engine, an adapter-aware
> gateway that keeps each adapter on the same server so it stays cached, and Kubernetes manifests with KEDA autoscaling
> on queue depth, latency and GPU utilization.
>
> I tested the failure cases on purpose: killing a worker under load, injecting out-of-memory errors, freezing the
> engine, and draining pods during scale-down. I'm now running it on real models on my RTX 5050, where I found that small-model
> decoding is limited by kernel-launch overhead rather than the GPU itself."

## 2. Numbers to remember

| Claim | Number | Where measured |
|---|---|---|
| Correctness | logits match HF / PEFT within 1e-4 | CPU tests |
| Routing cache hits | 96% of adapter requests went to a pod already holding the adapter, 0 evictions | CPU load test |
| Graceful drain | 95/95 requests OK while a worker drained | CPU load test |
| Hard failure | 92/93 OK when a worker was SIGKILLed (the 1 was mid-stream) | CPU load test |
| Batching gain | 6.9x throughput (183 → 1,254 tok/s) on the same hardware | CPU sweep |
| Queueing knee | p99 TTFT 31 → 215 ms between 20 and 35 req/s | CPU sweep |
| Warm-up | first request 1,902 ms → 108 ms warm | RTX 5050, SmolLM2-360M |
| GPU load test | 79/79 OK, TTFT p50 62 ms, 150 tok/s, ~25 tok/s per stream | RTX 5050, 4 req/s |
| LoRA size | rank 16 on q/k/v/o for Llama 3 8B = 26 MiB (0.17% of the model) | computed |
| KV cache | Llama 3 8B = 128 KiB per token (bf16, GQA) | computed |

Be ready to say which numbers came from the **tiny CPU demo model** and which from the **real GPU**.

---

## 3. Problems hit and how they were fixed

Interviewers love "tell me about a bug you found". Each one below has a problem, a root cause, a fix and a lesson.

### Performance and GPU

**1. Decode was ~10x slower than the hardware limit (overhead-bound)**
- *Problem:* SmolLM2-360M on the RTX 5050 produced ~25 tokens/s per user (41 ms between tokens).
  The weights are only ~0.7 GB, so the memory-bandwidth limit allows hundreds of tokens/s.
- *Root cause:* each token runs 32 layers, and each layer launches many small CUDA kernels from Python (eager PyTorch).
  For a small model, the CPU time spent *launching* kernels exceeds the GPU time spent *running* them.
- *Fix (planned):* CUDA graphs, or `torch.compile(mode="reduce-overhead")`, to capture the decode step's kernel sequence once
  and replay it with a single launch. That's what vLLM does. It needs static shapes (fixed batch-size buckets, fixed KV length with a mask).
- *Lesson:* "memory-bound" is the textbook answer for decode, but you have to **measure**. Small models are often launch-bound.

**2. First request took 1.9 s, later ones 0.1 s**
- *Root cause:* one-time CUDA initialization and kernel loading on the first forward pass.
- *Fix (planned):* run a warm-up generation before `/readyz` reports ready, so users never pay it.
- *Lesson:* readiness should mean "fast", not just "loaded".

**3. 4-bit (NF4) can be slower than bf16 on small models**
- *Finding:* reports on Blackwell GPUs show NF4 slower than bf16 for models under ~3B, because every step must dequantize the weights.
- *Decision:* laptop presets use bf16 for ≤1B models, and NF4 only when bf16 doesn't fit (3B, 8B).
- *Lesson:* quantization trades memory for compute. It's not automatically faster.

### Memory

**4. Loader would crash on large models under WSL2**
- *Problem:* the loader read the entire checkpoint into RAM before moving it to the GPU (15 GB for an 8B model).
  WSL2 only gets ~half the host's RAM by default.
- *Fix:* a streaming loader that reads, converts and places **one tensor at a time** (`safe_open`). Peak host RAM ≈ the largest tensor (~1 GB).
- *Lesson:* peak memory matters more than total. Design loaders for the machine they run on.

**5. Too-large KV cache gave a cryptic CUDA OOM**
- *Fix:* a VRAM preflight check (`Engine._check_vram`) computes KV bytes = 2 · layers · slots · KV-heads · seq · head_dim · bytes
  and compares it with `torch.cuda.mem_get_info()`. On failure it prints which `MAX_BATCH` / `MAX_SEQ_LEN` would fit.
- *Lesson:* fail fast, with actionable errors.

**6. Adapter loads repeated work**
- *Problem:* adapters were converted to the serving dtype on every load into the GPU.
- *Fix:* convert once when first read from disk, and keep the host copy in **pinned (page-locked) memory** so GPU copies use DMA.

### Compatibility and environment

**7. Docker image couldn't run on an RTX 50-series GPU**
- *Root cause:* the base image shipped CUDA 12.4, which has no kernels for Blackwell (sm_120).
- *Fix:* `python:3.12-slim` + the PyTorch `cu130` wheel (which bundles the CUDA runtime); the driver comes from the host.
- *Lesson:* the CUDA *runtime* lives in the image, the *driver* on the host, and the runtime must support your GPU architecture.

**8. `pip install -r requirements` could silently replace the GPU PyTorch**
- *Root cause:* `peft`/`transformers` depend on torch, so pip would pull a default build if torch wasn't installed yet.
- *Fix:* torch removed from the requirements files; the setup script installs the `cu130` torch **first**, then the
  dependent packages (pip sees torch already satisfied), then checks `torch.cuda.is_available()`.

**9. `pytest` couldn't import the project, but `python -m pytest` could**
- *Root cause:* `python -m` adds the current folder to `sys.path`; the bare `pytest` command doesn't.
- *Fix:* `pytest.ini` with `pythonpath = .`

### Reliability and correctness

**10. List mutated while iterating (engine)**
- *Bug:* the decode step removed cancelled requests from `self.running` while looping over it, which can skip elements.
- *Fix:* iterate over a copy (`list(self.running)`).

**11. Kubernetes would SIGKILL pods mid-drain**
- *Bug:* `terminationGracePeriodSeconds: 180` was less than preStop (3 s settle + 150 s drain) + uvicorn shutdown (30 s) = 183 s.
- *Fix:* raised to 200 s.
- *Lesson:* termination timeouts are a budget. Add up every phase.

**12. One request lost when a worker was killed**
- *Finding:* 92/93 succeeded. The failed one was already streaming tokens when its worker died.
- *Why not retry it:* the client already received part of the text. A replay on another pod would sample different text, so the client would see duplicates.
  The gateway retries only **before the first byte**.
- *Lesson:* for planned events, graceful drain (finish streams first) matters more than retries.

**13. Autoscaler demo still returned 503s at the peak**
- *Finding:* scaling 1 → 3 replicas worked, but at 45 req/s requests still failed, because all "replicas" shared the same 2 CPU cores.
- *Lesson:* the test validated the **control loop**, not capacity. Be explicit about what a test proves.

### Test-harness bugs (the system was fine, the test was wrong)

**14. `pkill -f` killed my own shell.** The pattern `loramesh.(worker|gateway)` also matched the shell command that contained it.
Fixed by anchoring: `pkill -f "^python3? -m loramesh\.(worker|gateway)"`.

**15. `lsof -ti:8001` also killed the gateway,** because it lists every process *connected* to port 8001, not just the listener.
Fixed with `lsof -ti tcp:8001 -sTCP:LISTEN`. *Lesson:* when a failure test fails, check the test before blaming the system.

### Documentation accuracy (caught by re-checking the arithmetic)
- NF4 single-stream bound corrected from ≈56 to ≈53 tok/s; NF4 compression for the quantized layers ~3.9x, not 3.6x.
- Linear layers are ~87% of Llama 3 8B's parameters, not 97% (the 128K-vocab embeddings are big).
- SwiGLU width description corrected (classic choice ⅔·4D; Llama 3 uses 3.5D).

### Model-capacity limit
**16. The "shout" adapter learned capitals but not exact copying.** A 4-layer, 0.8M-parameter demo model lacks the capacity
to copy sentences reliably. The pirate and count adapters (simpler patterns) worked perfectly.

---

## 4. Likely questions, with short answers

**Why serve LoRA adapters unmerged instead of merging them into the weights?**
Merging gives one model per adapter. Unmerged keeps one shared base $W$ and adds $s\,B(Ax)$ per request, so different adapters share one batch. The extra cost is <1% of FLOPs.

**Why compute $B(Ax)$ and not $(BA)x$?**
$Ax$ shrinks to rank $r$ first: $2r(d_{in}+d_{out})$ FLOPs per token. Forming $BA$ costs $d_{in}d_{out}r$, which is far more.

**Why is decode memory-bound in theory, and what did you actually see?**
Each step reads all the weights to produce one token per sequence: arithmetic intensity ≈ batch size, far below the GPU's ridge point. But on a small model I measured launch overhead dominating, and CUDA graphs address that.

**How big is the KV cache?**
2 (K and V) × layers × KV heads × head_dim × bytes per token. Llama 3 8B: 2·32·8·128·2 = 128 KiB/token. GQA (8 KV heads instead of 32) makes it 4x smaller.

**Continuous vs static batching?**
Static waits for the longest request in a group. Continuous admits and retires requests at **every decode step**, so freed slots are reused immediately.

**What would you improve in the KV cache?**
Paged attention (vLLM): a block pool plus per-sequence block tables. That removes the per-slot `max_seq` reservation, and allows prefix sharing.

**Why rendezvous hashing?**
Each adapter gets a stable home pod. Removing a pod moves only ~1/n of the adapters; `hash mod n` would remap nearly all of them, and every adapter cache would go cold.

**What does bounded load add?**
A cap of $(1+\varepsilon)\times$ average load, so a popular adapter spills to the next pod instead of overloading its home.

**Why power of two choices for base requests?**
"Always pick the least loaded" with stale data causes herding. Two random choices cut the worst-case imbalance from ~log n/log log n to ~log log n.

**Liveness vs readiness?**
Readiness = "should I get traffic now" (false while loading or draining). Liveness = "am I broken" (wedged engine, repeated OOM) → restart. Never put dependency checks in liveness.

**How does KEDA decide the replica count?**
Per trigger: `AverageValue` → ceil(total / target); `Value` → ceil(current × value / target). The HPA takes the max across triggers. Scale up immediately, scale down after a 5-minute window.

**Why not autoscale on CPU or memory?**
A GPU-bound process uses little CPU, and its memory is preallocated (KV cache). Queue depth and TTFT reflect the actual demand.

**How did you choose the scaling threshold?**
Little's law, L = λW: in-flight requests per replica = arrival rate × time per request. Set the target below the measured queueing knee.

**What happens on CUDA OOM?**
Shed the newest request, shrink the batch cap (it grows back gradually; AIMD), and free cached memory. Three OOMs in a row → liveness fails → restart, because a corrupted CUDA context can't be fixed in-process.

**How do you know it's correct?**
Logit-exact tests against Hugging Face and PEFT; KV-cache decode equals a full forward pass; batched output equals sequential output; plus failure tests via fault injection.

---

## 5. Honest limits (say these before they're asked)
- The headline routing and failure numbers come from a tiny CPU demo model; GPU results so far are on SmolLM2-360M.
- No cloud Kubernetes deployment yet. The manifests are schema-validated, and the autoscaling loop was demonstrated locally.
- The KV cache is slot-based (simpler, more wasteful than paged attention); there are no CUDA graphs yet.

---

## 6. Real-model adapter results (SmolLM2-360M on RTX 5050)

- Trained two LoRA adapters (rank 16, 3.28M params = 0.90% of the model, ~1 min per 300 steps), both served from ONE base model.
- **sql:** 0% → **100%** on 50 unseen test questions. **json-extract:** 0% → 32% (300 steps) → **46%** (1000 steps).

**17. A result that looked impossible was a measurement bug**
- *Problem:* the SQL adapter scored 0%, yet every printed example was exactly right.
- *Root cause:* the scorer picked JSON scoring if the filename contained "json", and `sql_test.jsonl` ends in ".jsonl".
- *Fix:* detect "sql" instead. Score went from 0% to 100%.
- *Lesson:* when results contradict what you can see, check the measuring tool first.

**18. Lower training loss ≠ better model**
- 1000 steps cut train loss from 0.36 to 0.15 (partly memorizing the 600 training sentences, seen ~100 times),
  but test accuracy rose only 32% → 46%. Always judge on held-out data.

**19. Pretrained knowledge can override the task**
- The adapter wrote "Praha" (the Czech name) instead of copying "Prague". The base model's world knowledge leaked
  into a pure-copy task. Fixes: loss only on the output tokens, more varied training data.

**Interview question: "How do you know your fine-tune worked?"**
Held-out test set with values never seen in training (new names, cities, departments), exact-match scoring,
base-vs-adapter comparison on identical prompts.

---

## 7. Running on a real Kubernetes cluster (kind, 3 nodes, Prometheus + KEDA)

**20. Worker pod restarted every 5 minutes and never became ready**
- *Symptom:* worker `0/1`, RESTARTS climbing exactly every 5 min; gateways also `0/1`.
- *Diagnosis:* `kubectl logs` → FileNotFoundError for model.safetensors; `kubectl describe` → "Startup probe failed: 503" x60;
  `kubectl exec ... ls -la` → the file EXISTED but was `-rw-------` (owner-only, root).
- *Root cause:* the image installed a newer transformers (5.27) that saves weights as 0600. Training ran as root at build time,
  but the container runs as uid 1000 for security, so it couldn't read its own model. The error said "No such file" — misleading.
- *Why every 5 min:* startupProbe = 30 checks x 10 s = 300 s, then kubelet restarts the container. Gateways waited because they
  only report ready when a worker is ready (correct behaviour).
- *Fix:* `chmod -R a+rX artifacts` in the Dockerfile. New pod ready in 11 s.
- *Lesson:* build-as-root / run-as-non-root is a classic container bug that only shows up on a real cluster. Verify with `ls -la`
  instead of trusting the error message.

**21. The status endpoint said "loading" after loading had failed** — fixed readiness to report `load failed: <error>`.
Error messages should say what actually happened.

**22. Dockerfile layer order** — moved model training before `COPY loramesh/`, so code edits reuse the cached training layer
(rebuild in seconds instead of ~5 minutes).

**23. Same image tag doesn't redeploy** — after rebuilding `:dev`, the pod kept running until `kubectl rollout restart`.
Production uses a unique tag per build (version or git commit).

**24. Helm `--wait` default timeout (5 min) too short on a laptop** for kube-prometheus-stack's first image pulls → raised to 15 min.

**25. Gateway HPA shows `cpu: <unknown>`** — kind has no metrics-server; CPU-based HPA needs it.

**Observed:** zero-downtime rolling update (`maxUnavailable: 0`): the old pod was removed only after the new one passed
readiness; first request routed `affinity` (adapter not yet resident), served by the worker pod by name.

**26. Deleting the only worker caused a 16-second outage — fixed with 2 replicas**
- *Test:* delete the worker pod while a 480-token stream + 3 req/s background traffic run through the gateway.
- *1 replica:* the stream finished (preStop drain worked, delete took 8.7 s), but 49/130 background requests (38%) got 503.
  Window ≈ new pod readiness (~11 s) + gateway DNS re-discovery (≤5 s).
- *2 replicas (KEDA minReplicaCount 2):* 130/130 OK, 1 transparent `retry:503`, stream finished.
- *Lessons:* draining is only safe if another replica can take new traffic. A PodDisruptionBudget protects against
  evictions (node drains), not `kubectl delete pod`. A live `kubectl patch` is configuration drift until it's committed
  to Git (the reason GitOps / Argo CD exists). On GPUs, min replicas is a cost-vs-availability decision.

**27. `kubectl apply` fought the autoscaler**
- *Symptom:* applying an unrelated change reported `deployment ... configured`: the manifest's `replicas: 1` reset KEDA's
  replica count, briefly dropping back to the single-worker setup that caused the outage in #26.
- *Fix:* removed `replicas` from the Deployment manifest; when an HPA/KEDA manages scaling, it must be the only owner of that field.

**28. Autoscaling verified on a real cluster: 2 → 3 → 2 workers**
- Under load, KEDA read 72 in-flight per worker (target 4) and added a 3rd worker within ~6 s of the reading;
  ready 18 s later and served traffic. Scaled back to 2 about 5 min after load ended (300 s stabilization window), via graceful drain.

**29. Overload beyond max replicas: backpressure, not collapse**
- 25 req/s x 200 tokens = ~5,000 tok/s offered vs ~620 tok/s capacity at the 3-replica cap (KEDA wanted ~36).
- Metric plateaued at exactly 72 = 8 running + 64 queued per worker (all queues full); extra requests got 429 → gateway retry → 503.
  Only 417/2,252 OK, and successful ones waited 26 s p50 for the first token.
- Lesson: a 64-deep queue turns overload into huge waits (Little's law: wait ≈ queue / throughput). A smaller MAX_QUEUE rejects
  sooner but keeps accepted requests fast; size it from the latency target.

**30. The load test broke, not the cluster**
- `kubectl port-forward` died mid-test (it tunnels everything to one pod through the API server); 826 requests failed client-side
  and the metric fell to 0. Port-forward is a debug tool; load tests should run inside the cluster against the Service.
- The traffic that did get through: TTFT p50 21 ms, 1.5 in-flight per worker → below the scale threshold. Choosing the
  threshold needs a measured sweep between "too light" (8 rps x 60 tok) and "far too heavy" (25 rps x 200 tok).

**31. Clean autoscaling run with in-cluster load generation**
- Load generator run as a temporary pod against the gateway Service (`kubectl run -i --rm ... python - < loadtest.py`), no tunnel.
- 10 req/s x ~116 tokens for 90 s: 683/683 OK, 0 errors; scaled 2 → 3 (new pod served traffic); 789 tok/s (vs 623 through port-forward).
- TTFT p50 138 ms but p99 24 s: offered ~1,160 tok/s vs ~790 capacity, so a queue built while the 3rd replica came up.
  The p50/p99 gap is the cost of scale-up lag; fixes: scale earlier (lower threshold), keep warm headroom, or more max replicas.
- Client-side inter-token latency showed 0.04 ms p50 because the proxy coalesces SSE chunks; use the worker's own ITL histogram.

**32. "configured" on every apply, but nothing changed**
- `kubectl apply` reported the PDB as `configured` every time; `kubectl diff` (asks the server what would actually change) showed
  nothing. A cosmetic quirk. Lesson: check the real difference instead of trusting the message.

## 8. Helm chart (deploy/helm/loramesh)

**33. Packaged the Kubernetes setup as a Helm chart**
- Values layering (values.yaml → values-kind.yaml / values-gpu.yaml → --set); optional pieces as switches (GPU, PVC, HPA,
  ServiceMonitors, each KEDA trigger); release-prefixed names + instance-scoped selectors so two releases can share a namespace.
- No `replicas` when KEDA is on (lesson #27); `checksum/config` pod annotation so config changes roll pods automatically;
  adapter PVC kept on uninstall; `helm test` pod sends a completion through the gateway Service.
- Validation: helm lint --strict, kubeconform 11/11 (kind) and 12/12 (GPU), field-by-field match with the Kustomize setup that ran.
- **Bug caught by kubeconform:** pod labels listed `app.kubernetes.io/instance` twice; Python's YAML loader silently kept one,
  so my own comparison missed it. Strict parsers catch what lenient ones hide.
- On the cluster: install ready in 18 s, `helm test` passed in 3 s; upgrade `MAX_QUEUE=16` rolled both workers automatically
  (zero downtime) while gateways were untouched; `helm rollback` restored 64 as a new revision 3.
- Migration: Helm refuses to adopt objects created by `kubectl apply` (a safety feature) → removed the Kustomize deployment first.

**34. OOM fault test on Kubernetes: 369/372 OK**
- Injected 3 consecutive simulated CUDA OOMs into one worker under 6 req/s.
- Worker shed one request per OOM, cut its batch size to 1 (AIMD), marked itself unhealthy → readiness false (gateway stopped
  routing to it) → liveness failed 3x10 s → kubelet restarted it → ready again ~45 s after the fault.
- Only the 3 deliberately shed requests failed; the other worker served everything else.

## 9. Terraform + Argo CD (deploy/terraform, docs/11)

**35. The whole platform from one `terraform apply`**
- Providers tehcyx/kind 0.13.0 + hashicorp/helm 3.3.0 (v3 syntax: `kubernetes = {...}` attribute). Resources: kind cluster,
  `terraform_data` + local-exec to `kind load` images, Helm releases for kube-prometheus-stack 97.3.1, KEDA 2.21.2, Argo CD 10.21.2,
  and a tiny local chart holding the Argo CD Application (a raw manifest would fail at plan time: its CRD doesn't exist yet).
- Deleted the hand-built cluster, then `terraform apply`: 6 resources in ~8 min, `validate` passed first time. Independent
  resources ran in parallel (image loading slowed to 5.5 min competing for CPU/disk).
- Pinned the chart versions after the first apply → `plan`: no changes (idempotent). Lock file committed; state file git-ignored
  (it contains cluster credentials).

**36. GitOps with Argo CD: Git is the only way to change the system**
- Argo CD deployed LoRAMesh from GitHub (deploy/helm/loramesh + values-kind.yaml); no manual `helm install`.
- Changed MAX_QUEUE 64 → 16 in values-kind.yaml (the overload-test fix) → `git push` → workers rolled automatically within 30 s.
- Self-heal: `kubectl patch` set MAX_QUEUE=999 → reverted to 16 within 20 s (tested twice). Fixes the drift problem from #26.
- Terraform builds the platform (created once, destroyed whole); Argo CD owns the app (changes often, continuously reconciled).

**37. Argo CD reported the app Degraded — its health check surfaced a real gap**
- App `Synced` but `Degraded`; per-resource health was empty (Argo CD 3.x no longer stores it in the Application status),
  so I read `.status.health`: "Caused by HorizontalPodAutoscaler loramesh-gateway".
- HPA condition: ScalingActive=False, FailedGetResourceMetric: `metrics.k8s.io` not found. kind ships without metrics-server,
  so the CPU-based gateway HPA could never scale (the `cpu: <unknown>` noted in #25).
- Fix: added metrics-server as one more `helm_release` in Terraform (`--kubelet-insecure-tls`, local only). `plan`: 1 to add,
  0 to change — only the new piece was created. Result: `kubectl top` works, HPA `cpu: 4%/70%`, Argo CD `Synced Healthy`.
- Lesson: a health dashboard is only useful if it's accurate; here it turned a quiet `<unknown>` into a visible red status.

### 38. The virtual cluster's own control plane counts against the user's quota
- **Symptom:** `demo_env.sh create alice` timed out; the gateway returned 503 and the worker pod never existed on the host.
- **Evidence:** in the virtual cluster, a `SyncError` event: `exceeded quota: demo-quota, requested: limits.memory=2Gi, used: limits.memory=4778Mi, limited: limits.memory=6Gi`.
- **Cause:** vCluster runs every pod (its own control plane, CoreDNS, then our app) as a real pod in the host namespace, so they all draw on one quota. The control plane plus CoreDNS plus the gateway had already used 4.7 GB of the 6 GB memory-limit budget.
- **Fix:** limits.memory 6Gi → 10Gi. Measured full environment: requests 970m CPU / 1.6 GB memory, limits 6.8 GB, 4 pods.
- **Lesson:** size a tenant quota for the platform overhead plus the app, and read the quota's Used column. Requests are what's actually reserved; limits are only ceilings.

### 39. An expiry that never ran: the reaper was never installed
- **Symptom:** a 15-minute demo environment was still alive 29 hours later.
- **Cause:** the one-time `demo_env.sh setup` step was skipped, so no CronJob existed (`kubectl -n demo-reaper get jobs` → none).
- **Fix/proof:** ran setup; the first job (4 s) logged `demo-alice: EXPIRED 106254 s ago -> deleted`.
- **Lesson:** a cleanup mechanism needs its own health check. The runbook now checks that the CronJob exists and that its last run is recent.
