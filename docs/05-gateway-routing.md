# 05 · Stage 4: The adapter-aware gateway (discovery, hashing math, retries)

**Code:** `loramesh/router.py` (pure policy), `loramesh/gateway.py` (I/O) · **Tests:** `tests/test_router.py`
**Run:** `WORKER_URLS=http://127.0.0.1:8001,http://127.0.0.1:8002 PORT=8080 python -m loramesh.gateway`

---

## 1. Why not just a Kubernetes Service?

A ClusterIP Service balances **connections** at L4, round-robin or random. For LLM serving that's poor:
* It's **adapter-blind**: requests for `pirate` scatter over all pods, every pod must load `pirate`, and with many
  adapters every pod's small slot cache thrashes (guide 03 §5).
* It's **load-blind**: a 10-second streaming request and a 50 ms one count the same.
* It can't **retry on another pod** when one is draining or OOM-shedding.

So the gateway reads the request (L7), knows each pod's state, and chooses.

## 2. Discovery and state

* **Discovery:** in Kubernetes, `WORKER_DNS=loramesh-worker-headless.loramesh.svc.cluster.local`. A *headless* Service
  (`clusterIP: None`) returns one A record per **ready** pod, re-resolved every 5 s. Locally, `WORKER_URLS` is a static list,
  and `POST/DELETE /gateway/workers` registers workers (the local autoscaler uses this).
* **State:** every `POLL_INTERVAL` (1 s) the gateway GETs `/state` from each pod: `ready`, `draining`, `queue_depth`,
  `running`, `resident_adapters`. Two consecutive failures mark a pod not ready.
* **Staleness fix:** a poll is up to 1 s old, and at 50 rps that's 50 routing decisions on stale data. So each
  `WorkerView` also counts `local_inflight` (requests this gateway has open to that pod right now):
  $$\text{load} = \max(\text{queue\_depth} + \text{running},\ \text{local\_inflight})$$

## 3. The policy (`router.choose`)

```
candidates = ready ∧ ¬draining
base model request  → power-of-two-choices                                     "p2c"
adapter request     → cap = ⌈(1+ε)(Σ load + 1) / n⌉
                      1. warm pods (adapter resident) with load < cap → least loaded   "warm"
                      2. else highest rendezvous score with load < cap                "affinity"
                      3. else least loaded overall                                    "overflow"
then append the remaining candidates by load, as the retry order
```

### 3.1 Rendezvous (highest-random-weight) hashing
For adapter $k$ and pod $n$, compute a pseudo-random score $h(k\Vert n)$ (first 8 bytes of SHA-256).
The adapter's **home** is $\arg\max_n h(k\Vert n)$.

* **Uniform:** scores are i.i.d., so each of $n$ pods is the max with probability $1/n$. Adapters spread evenly.
  (`test_affinity_is_stable_and_spread`: 400 adapters over 4 pods, each pod gets 25% ± 7%.)
* **Minimal disruption when a pod leaves:** removing pod $p$ changes the argmax **only** for keys whose max *was* $p$.
  Everyone else's maximum is still present. Only the $\approx 1/n$ of adapters homed on $p$ move. (`test_rendezvous_minimal_disruption`)
* **When a pod joins:** key $k$ moves iff the new pod's score beats all $n$ old scores, with probability $1/(n+1)$.
  Compare `hash(k) mod n`: going from $n$ to $n+1$ pods remaps about $n/(n+1)$ of all keys, which is nearly every adapter cache going cold at once.
* **Coordination-free:** every gateway replica computes the same answer from the same pod names, with no shared state needed.

(Ring-based consistent hashing gives the same properties with $O(\log n)$ lookups and needs virtual nodes for balance.
At tens of pods the $O(n)$ rendezvous scan is simpler and plenty fast.)

### 3.2 Bounded loads (consistent hashing with bounded loads, Mirrokni–Thorup–Zadimoghaddam)
Pure hashing has a flaw: a **hot** adapter piles all its traffic onto one pod. The fix is a capacity cap:
$$\text{cap} = \left\lceil (1+\varepsilon)\cdot\frac{\sum_i \text{load}_i + 1}{n}\right\rceil$$
A pod at or above the cap is skipped and the request spills to the next pod in hash order. No pod exceeds $(1+\varepsilon)\times$ the
average, and keys still prefer their home. $\varepsilon$ trades **cache affinity** (large ε) against **balance** (small ε). We use 0.25.
(`test_bounded_load_spills_hot_adapter`.) Envoy has the same idea as `hash_balance_factor` (125 means ε = 0.25).

### 3.3 Warm first
If the adapter is already resident somewhere under the cap, that pod wins even over the hash home: a warm hit costs nothing,
and a cold load costs storage + PCIe time and may evict someone else.

### 3.4 Power of two choices (base-model requests)
Base requests have no affinity, so we just want balance. "Always pick the least loaded" with stale data causes **herding**:
every gateway sends its next burst to the same "emptiest" pod. Pick **two pods at random and take the less loaded** instead.
Classic balls-into-bins results: random placement gives max load $\Theta(\log n/\log\log n)$ above average, while two choices give
$\Theta(\log\log n)$, an exponential improvement from one extra sample. (`test_p2c_for_base_avoids_busy_pod`: an overloaded pod is never chosen.)

## 4. Proxying and retries (`gateway.completions`)

1. Read the body once (`raw`), parse the adapter, call `choose`.
2. Open an upstream **streaming** request with `httpx` (`send(..., stream=True)`).
3. If it fails **before any bytes reached the client**, try the next candidate (up to `RETRIES=2`):
   connect error (pod died), **503** (draining / loading / OOM-shed; the pod is also marked unready until the next poll), **429** (queue full).
4. Otherwise stream bytes through unchanged (`aiter_raw`). 4xx errors like 404 unknown-adapter are returned as-is, since retrying wouldn't help.
5. `finally:` close upstream and decrement `local_inflight`. That also runs when the *client* disconnects, which propagates cancellation to the worker.

**Why not retry mid-stream?** The client has already received tokens. A replay on another pod would sample different
text (temperature > 0) and the client would see duplicated or garbled output. Such requests fail and the client retries.
That's why **graceful drain** (finishing streams before shutdown) matters far more than retries for planned events.

Response headers `X-Served-By` and `X-Route-Reason` make every decision observable. Metrics: `gateway_route_decisions_total{reason}`,
`gateway_retries_total{cause}`, `gateway_requests_total{worker,adapter,code}`, `gateway_upstream_ttfb_seconds`.

## 5. Measured behaviour (2 CPU workers, 2 adapter slots each)

| Experiment | Result |
|---|---|
| 6 rps × 25 s, Zipf over {base, shout, pirate, count} | 146/146 OK. Adapter requests: 75 `warm`, 3 `affinity` (first sight). `count` → 100% worker-1, `pirate` → 100% worker-2. Each worker: 2 adapter loads, **0 evictions** |
| Drain worker-1 at t=5 s under load | **95/95 OK**. One request hit the draining pod, got 503 and was transparently retried (`retry:503`) |
| `kill -9` worker-2 at t=5 s under load | **92/93 OK**. 2 new requests hit connection errors → retried on worker-1. The 1 failure was a stream already in progress on the killed pod (can't be replayed, §4) |

## 6. Production alternatives
* **Envoy:** `hash_policy: [{header: {header_name: x-adapter}}]` with `lb_policy: RING_HASH` or `MAGLEV`, plus `hash_balance_factor`
  for bounded load and outlier detection for ejection. Same algorithm family, battle-tested data plane, but no "warm" signal.
* **Kubernetes Gateway API Inference Extension:** an "endpoint picker" for model servers that considers queue length and loaded LoRA adapters.
  It's the standardized form of what this gateway does.

## 7. Exercises
1. Sweep ε ∈ {0, 0.25, 1, ∞} under a skewed Zipf (s = 1.5) and plot evictions vs p99 TTFT.
2. Replace the 1 s polling with workers *pushing* state changes (e.g. via SSE). What does that cost at 100 pods?
3. Add hedged requests for base-model traffic: send to a second pod if the first hasn't returned a byte within p95 TTFT.
