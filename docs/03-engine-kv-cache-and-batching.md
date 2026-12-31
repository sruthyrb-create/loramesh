# 03 · Stage 2: The engine (KV cache, continuous batching, adapter cache, OOM recovery)

**Code:** `loramesh/engine.py`, `loramesh/adapters.py`, `KVCache` in `loramesh/model.py` · **Tests:** `tests/test_engine.py`

---

## 1. Autoregressive generation and why we need a KV cache

A language model gives $p(x_{t+1}\mid x_{\le t})$. To generate $n$ tokens you run $n$ forward passes, appending
each sampled token. Done naively, step $t$ re-processes all $t$ previous tokens, which costs $O(n^2)$ token-forwards in total.

**Observation:** with a causal mask, token $i$'s keys and values never change once computed (they don't depend on later tokens).
So we compute them once and **cache** them. Each new step computes Q/K/V only for the one new token and attends over the cache:

| Phase | Input | Work | Bottleneck | User-visible metric |
|---|---|---|---|---|
| **Prefill** | whole prompt ($T$ tokens) | fill cache positions $0..T-1$, sample 1st token | compute (intensity ≈ $T$) | **TTFT** = queue wait + prefill |
| **Decode** | 1 token per sequence | write 1 cache position, attend over all | memory bandwidth (guide 02 §3) | **ITL** (inter-token latency) |

`test_kv_cache_decode_equals_full_forward` proves prefill + cached decode equals a full forward at every position.

## 2. Our KV cache: slot-based and static

```
k[layer], v[layer] : [S slots, H_k heads, M max_seq, d_h]       (preallocated once at startup)
```
* Each running request owns one **slot**. Prefill writes `k[slots, :, :T] = K_prompt`.
* Decode writes one position per row with advanced indexing: `kc[slots, :, pos] = k[:, :, 0]`. Every row has a different `pos`.
* **Memory:** $2\cdot L\cdot S\cdot H_k\cdot M\cdot d_h\cdot\text{bytes}$. For Llama 3 8B: 128 KiB/token, so 16 slots × 2048 = **4 GiB** (`KVCache.bytes_needed`).
* **Trade-off:** each slot reserves $M$ positions even for a 20-token chat. That's internal fragmentation.
  **PagedAttention** (vLLM) fixes it like OS virtual memory: the cache is a pool of 16-token *blocks*, and each sequence has a
  *block table* mapping logical positions to physical blocks. Waste is under one block per sequence, and identical prefixes can share
  blocks (prefix caching). We chose slots because the indexing is easy to read. Exercise 3 upgrades it.

### Ragged batched decode
Rows have different lengths. One forward handles them with:
* `positions[b] = pos_b`, so RoPE rotates each row by its own position.
* `kv_len = max_b pos_b + 1`, so we only attend over the prefix that anyone needs.
* a boolean mask $\text{mask}_{b,j} = [\,j \le \text{pos}_b\,]$, so row $b$ never sees stale cache entries beyond its length.

`test_ragged_batched_decode` checks the batched result against separate runs.

## 3. Continuous (iteration-level) batching

**Static batching** groups N requests, runs until the *longest* finishes, then takes the next group. Short requests wait
on long ones, and slots sit idle after a row finishes.

**Continuous batching** (Orca, OSDI '22) makes scheduling decisions **every decode step**:

```
time →   step1  step2  step3  step4  step5  step6
slot 0:  [A pre] A      A      A·done [D pre] D
slot 1:  [B pre] B      B      B      B      B·done
slot 2:         [C pre] C      C·done [E pre] E
```

Finished rows leave at once, and waiting requests are prefilled into the freed slot on the next iteration.

### The loop (`Engine._loop`), one iteration
1. **Commands:** run anything queued by other threads (e.g. "pre-warm adapter X"). Only the engine thread touches GPU state, so no locks are needed around forward passes.
2. **Admit** (`_admit`), while `running < batch_limit` and a KV slot is free and `admitted < max_prefills_per_step`:
   - acquire an **adapter slot** (may load or evict, §5). If every adapter slot is pinned, skip this request
     (put it back) rather than block the queue (avoids head-of-line blocking).
   - take a **KV slot**, run **prefill**, sample the first token → **TTFT** is recorded here.
3. **Decode** (`_decode_step`): one batched forward over *all* running rows (each with its own adapter index), sample, append.
4. **Retire** finished rows (EOS, `max_tokens`, or cache full): free KV slot, unpin adapter, emit the final event.

`max_prefills_per_step` matters: a prefill pauses every running decoder for that iteration, so a burst of long prompts
causes an ITL spike for everyone. Production engines use **chunked prefill**, splitting a long prompt into pieces that piggyback
on decode steps, so each iteration has a bounded token budget.

`test_batched_equals_sequential_greedy`: greedy outputs are identical whether a request runs alone or with others.
Batching is exact, not approximate.

## 4. Sampling (`Engine._sample`), per-row parameters in one vectorized call

* **Temperature $\tau$:** $p_i \propto \exp(z_i/\tau)$. $\tau\to0$ gives argmax (we special-case $\tau=0$ as greedy).
  $\tau>1$ flattens the distribution.
* **Top-p (nucleus):** sort probabilities descending and keep the smallest prefix whose mass reaches $p$, renormalize, sample.
  The implementation drops token $k$ if the mass *before* it already exceeds $p$: `(cumsum - p_k) > top_p`.
  That always keeps at least one token.
* **Incremental detokenization:** tokens are pieces of UTF-8, and one emoji can span several tokens. We decode the whole
  generated sequence and send only the new suffix. If it ends in U+FFFD (an incomplete character), we hold it back.

## 5. The adapter registry: a 3-tier cache (`adapters.py`)

```
disk / PVC (all adapters, PEFT dirs) ──► host RAM (LRU, parsed tensors) ──► GPU slots (LRU, ref-counted)
          ~ms–100ms (storage)                ~ms (PCIe copy)                    0 (already resident)
```
* `acquire(name)`: resident → bump refcount, mark most-recently-used. Otherwise take a free slot or evict the
  **least-recently-used slot with refcount 0**, then copy $A,B$ into the slot tensors (`write_slot`) and set $s=\alpha/r$.
* **Pinning:** a slot in use by any running request is never evicted, because changing weights mid-generation would corrupt the output.
* **Validation:** rank > `LORA_MAX_RANK` or targets that weren't injected are rejected with a clear error (no silent mismatch).
* **Why routing affinity matters (guide 05):** if every pod sees every adapter, a pod with 8 slots and 50 popular adapters
  evicts constantly (**thrashing**). Sending each adapter to a consistent "home" pod keeps its working set small.
  In our 4-adapter load test with 2 slots per pod, each worker did **2 loads and 0 evictions**.

`test_lru_eviction_with_two_slots`: shout, pirate, count, pirate → `shout` (least recently used) was evicted.

## 6. Failure handling inside the engine

| Failure | Detection | Response | Test |
|---|---|---|---|
| CUDA OOM during a step | `torch.cuda.OutOfMemoryError` | Shed the newest request (error "retry"), cut `batch_limit` to the current running count, `empty_cache()`. Every 50 good steps `batch_limit += 1` (**AIMD**, like TCP congestion control) | `test_oom_recovery_sheds_one_request_and_keeps_serving` |
| OOM storm (3 in a row) | counter | `healthy = False` → `/healthz` 500 → kubelet restarts the container | `test_three_consecutive_ooms_mark_unhealthy` |
| Engine wedged (hung kernel, deadlock) | heartbeat timestamp stops moving | `/healthz` 500 after `LIVENESS_STALL_S` | verified live in guide 04 |
| Unknown / invalid adapter | `AdapterError` | that request errors, slots released | `test_unknown_adapter_errors_cleanly` |
| Client disconnects | worker cancels the request | row removed next iteration, slots freed | verified live in guide 04 |

**Why restart instead of repairing in-process?** Some CUDA errors (illegal memory access, a corrupted context) poison the
whole CUDA context for the process. Process restart is the only reliable reset, and Kubernetes liveness probes make that automatic.
OOM is the recoverable case, so we handle it in-process first.

**Fault injection** (`fault_oom`, `fault_hang_s`, exposed at `POST /admin/fault` when `ENABLE_FAULT_INJECTION=1`) lets you
test all of this on a CPU.

## 7. Threading model

One background thread owns the model and the GPU. PyTorch releases the Python GIL inside its kernels, so the
asyncio web server stays responsive while the GPU works. Other threads communicate only through
`submit()` (thread-safe queue + condition variable), `cancel()` (a flag), and `call_in_loop()` (a command plus a `Future`).

## 8. Exercises
1. Set `max_prefills_per_step=8` and send 8 long prompts while a stream is running. Plot the stream's ITL from `/metrics`.
2. Add a `stop` strings parameter (finish when generated text ends with any stop string).
3. Implement a paged KV cache: a pool `[num_blocks, H_k, 16, d_h]` plus a per-request block table. Keep `tests/test_model_math.py` passing.
4. Add prefix caching: hash the first $k$ prompt blocks and reuse cached K/V for an identical system prompt.
