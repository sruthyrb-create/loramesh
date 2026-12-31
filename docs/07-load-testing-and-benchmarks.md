# 07 · Stage 6: Load testing, queueing theory, and our measured results

**Code:** `scripts/loadtest.py` · **Results:** `results/*.json` (regenerate with the commands below)

---

## 1. How to load-test an LLM server properly

### Open loop, not closed loop
A *closed-loop* tester (N virtual users, each waits for its reply before sending again) automatically slows down when the server
slows down, so it never sees the queue it would have built. That's "coordinated omission". Real users arrive whether or not
the server is busy. `loadtest.py` is **open-loop**: it schedules arrivals on a timer and fires each one in its own task.

### Poisson arrivals
Inter-arrival gaps are drawn from an exponential distribution, $\Delta \sim \mathrm{Exp}(\lambda)$ (`rng.expovariate(rps)`).
That gives a Poisson process: memoryless and bursty, which is what you get from many independent users. A fixed gap
($1/\lambda$) would hide the bursts that actually fill queues.

### Zipf adapter popularity
Real adapter traffic is skewed: a few adapters are hot, and there's a long tail. The rank-$k$ adapter gets $p_k \propto 1/k^s$. With $s=1$ over
`[base, shout, pirate, count]` the weights are $1, \tfrac12, \tfrac13, \tfrac14$, i.e. 48% / 24% / 16% / 12%. Raise `--zipf` to stress
the bounded-load routing (guide 05 §3.2).

### What we measure (from the SSE stream, client side)
| Metric | Definition | Why it matters |
|---|---|---|
| **TTFT** | request sent → first non-empty token | perceived responsiveness; includes queueing + prefill |
| **ITL** | gap between consecutive tokens | streaming smoothness; equals the decode step time |
| **E2E** | request sent → `[DONE]` | total latency |
| **Throughput** | generated tokens / wall time | capacity / cost efficiency |
| **Goodput** | *successful* requests / s | throughput that actually served users |
| `served_by_adapter` | adapter → pod histogram | verifies routing affinity |

Always report **percentiles** (p50, p90, p99), not means. One user request often fans out into many calls, and the slowest
one sets the experience, so tails dominate.

## 2. The queueing knee

For a single-server queue with arrival rate $\lambda$ and service rate $\mu$, utilization $\rho = \lambda/\mu$, and (M/M/1) mean time in system:
$$W = \frac{1}{\mu - \lambda} = \frac{1}{\mu}\cdot\frac{1}{1-\rho}$$
At $\rho=0.5$ waits are 2× the service time, at 0.9 they're 10×, and as $\rho\to1$ they're unbounded. Latency stays flat, then bends upward sharply.
An LLM server is gentler at first because **batching raises $\mu$ as load grows** (guide 02 §3), but it still hits a wall when the batch
cap and KV slots are full and requests start queueing. **The autoscaler's job is to keep every replica left of the knee.**

## 3. Our results (CPU sandbox: 2 workers + gateway + load generator sharing 2 cores, tiny model, 40 tokens per request)

### Saturation sweep
| Offered rps | OK / sent | Throughput (tok/s) | TTFT p50 / p99 (ms) | ITL p50 (ms) | E2E p99 (s) | Errors |
|---|---|---|---|---|---|---|
| 4 | 70 / 70 | 183 | 10.4 / 36.7 | 3.9 | 0.31 | – |
| 10 | 133 / 133 | 345 | 9.6 / 26.9 | 3.8 | 0.38 | – |
| 20 | 287 / 287 | 749 | 11.3 / 30.8 | 5.2 | 0.53 | – |
| 35 | 483 / 483 | 1,254 | 13.7 / **215** | 7.0 | 0.62 | – |
| 60 | 708 / 838 | 1,505 | **2,775 / 3,668** | 9.2 | 4.18 | 130 × 503 |

How to read it:
* **4 → 35 rps: throughput ×6.9 on the same hardware.** Mean decode batch size was 3.6 (`decode_batch_size_sum / _count` = 30,983 / 8,611).
  More concurrent requests share each weight read: the memory-bound batching effect from guide 02.
* **ITL creeps up** (3.9 → 9.2 ms): bigger batches make each step a little slower, the cost of the throughput gain.
* **35 rps is the knee:** p50 TTFT barely moves but **p99 jumps 7×** as bursts start to queue. Tails go first.
* **60 rps is past saturation:** TTFT p50 is 2.8 s (everyone waits), worker queues hit `MAX_QUEUE`, they return 429, the gateway retries other pods,
  finds them full too, and returns 503 with `Retry-After`. That's bounded failure instead of unbounded latency.
* **Autoscaling target:** scale out well before the knee, e.g. in-flight per replica ≈ 60% of what a replica holds at 20–35 rps here.

### Routing and failure tests
| Test | Result |
|---|---|
| 6 rps, Zipf, 25 s | 146/146 OK, p50 TTFT 12.5 ms, 75/78 adapter requests routed `warm`, 0 adapter evictions |
| drain one worker mid-load | 95/95 OK (1 transparent retry) |
| `kill -9` one worker mid-load | 92/93 OK (2 transparent retries; 1 in-flight stream lost) |
| elastic 2 → 45 → 2 rps with local autoscaler | 1 → 3 → 1 replicas; quiet phases 100% OK including drained pods (guide 06 §8) |

**Caveat.** These are CPU numbers on a 0.8M-parameter model in a 2-core sandbox. They validate *behaviour* (routing, batching gains,
the knee, failure handling), not GPU performance. Guide 08 lists the runs to do on a real GPU.

## 4. Reproduce
```bash
bash scripts/run_local.sh 2
for r in 4 10 20 35 60; do python scripts/loadtest.py --rps $r --duration 15 --max-tokens 40 --seed $r --out results/sweep_$r.json; done
curl -s localhost:8001/metrics | grep decode_batch_size_
bash scripts/run_local.sh stop
```

## 5. Exercises
1. Plot TTFT p50/p99 and throughput vs offered rps from `results/sweep_*.json`, and mark the knee.
2. Re-run the sweep with `MAX_BATCH=2` and `MAX_BATCH=32`. Explain the change in the knee using Little's law.
3. Write a closed-loop tester (N users in a loop) and compare its p99 to the open-loop one at the same average rate.
