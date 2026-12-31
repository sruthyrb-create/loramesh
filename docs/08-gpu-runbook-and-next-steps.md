# 08 · Running it for real on a GPU, comparing with vLLM, and where to go next

Everything so far ran on CPU with a tiny model. This is the checklist for the real thing.
None of the GPU numbers below are measured yet: they're the experiments to run, with the predictions from guide 02 to check against.

---

## 1. Single GPU box first (no Kubernetes)

Cheapest options: GCP `g2-standard-8` (1× L4), AWS `g6.xlarge` (L4) or `g4dn.xlarge` (T4). Use a Deep Learning image with the NVIDIA driver installed.

```bash
git clone <your repo> && cd loramesh
pip install -r requirements-dev.txt
huggingface-cli login                      # accept the Llama 3 license on the Hub first

# 1) Correctness on the real checkpoint (expect top-1 agreement ≈ 1.0)
python scripts/verify_against_hf.py --model meta-llama/Meta-Llama-3-8B          # L4 / A10G
python scripts/verify_against_hf.py --model meta-llama/Meta-Llama-3-8B --nf4    # T4

# 2) Real adapters: train two on your own data (one example per line, .txt or .jsonl with "text")
python scripts/train_lora.py --base meta-llama/Meta-Llama-3-8B --data support.jsonl \
   --out adapters/support --rank 16 --targets q_proj,k_proj,v_proj,o_proj --steps 500 --seq 512 --bs 8 --lr 2e-4
#    ...or download public PEFT LoRAs for Llama-3-8B (rank ≤ 16, targets ⊆ LORA_TARGETS)

# 3) Serve
MODEL=meta-llama/Meta-Llama-3-8B ADAPTER_DIR=adapters QUANTIZATION=nf4 DTYPE=float16 \
LORA_SLOTS=8 MAX_BATCH=16 MAX_SEQ_LEN=2048 python -m loramesh.worker          # T4
MODEL=meta-llama/Meta-Llama-3-8B ADAPTER_DIR=adapters LORA_SLOTS=8 MAX_BATCH=8 \
MAX_SEQ_LEN=2048 python -m loramesh.worker                                     # L4 (bf16)
```
Note: for a real model, change `scripts/loadtest.py`'s prompts to something meaningful for your adapters.

## 2. GPU experiments to run (and what theory predicts)

| Experiment | How | Prediction (guide 02/03) |
|---|---|---|
| Single-stream decode tok/s | 1 request, 256 tokens, temperature 0 | ≤ bandwidth ÷ weight bytes: L4 bf16 ≈ 19 tok/s, NF4 ≈ 53 (minus dequant overhead) |
| Batch scaling | `loadtest.py` sweep, read `decode_batch_size` and tokens/s | near-linear tokens/s growth with batch until KV slots / `MAX_BATCH` fill |
| TTFT vs prompt length | prompts of 128 / 512 / 2048 tokens | grows ~linearly (prefill is compute-bound); FlashAttention keeps memory flat |
| Multi-LoRA overhead | same load, all `base` vs mixed 8 adapters | a few % slower (gather + 2 small bmm per projection) |
| Adapter cold load | `loramesh_adapter_load_seconds` from disk vs host | storage read dominates; host→GPU copy of 26 MiB ≈ ms |
| Thrash vs affinity | 2 workers, 20 adapters, `LORA_SLOTS=4`, gateway vs round-robin | evictions/s and p99 TTFT much lower with the gateway |
| OOM path | `MAX_BATCH=64 MAX_SEQ_LEN=8192` on a T4 → real `OutOfMemoryError` at startup or under load | a fixed preallocated cache fails at **startup** (good: fails fast); runtime OOM from activations is shed and recovered |
| Autoscaling | kind-cpu overlay locally, then gpu overlay on GKE/EKS | replicas follow in-flight/TTFT; scale-down drains with no errors |

## 3. The same thing with vLLM (the production reference)

```bash
pip install vllm
vllm serve meta-llama/Meta-Llama-3-8B --enable-lora --max-loras 8 --max-lora-rank 16 \
     --lora-modules support=adapters/support pirate=adapters/pirate --max-model-len 4096
curl localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"model": "support", "prompt": "...", "max_tokens": 64}'
# T4: add --dtype float16 --quantization bitsandbytes (or serve an AWQ checkpoint with --quantization awq); L4: --quantization fp8
```

| Capability | This repo | vLLM |
|---|---|---|
| Continuous batching | ✓ iteration-level loop | ✓ + **chunked prefill** |
| KV cache | static slots (simple, fragmenting) | **PagedAttention** blocks, prefix caching |
| Multi-LoRA in one batch | ✓ gather + bmm | ✓ **Punica/SGMV** fused kernels |
| Adapter LRU (GPU ↔ CPU) | ✓ 3-tier | ✓ `--max-loras` / `--max-cpu-loras` |
| Quantization | int8, NF4 | AWQ, GPTQ, FP8, bitsandbytes, … |
| Kernel launch overhead | eager PyTorch | **CUDA graphs** for decode |
| Readable in an afternoon | ✓ | no (it's an industrial engine) |

**Using vLLM inside this mesh:** the gateway, Kubernetes manifests, KEDA and drain logic don't care what engine runs in the pod.
Point the worker Deployment at a vLLM image and adapt the gateway's `poll_one` to read vLLM's `/metrics`
(`vllm:num_requests_waiting`, `vllm:num_requests_running`) and `/v1/models` (loaded LoRAs). Then the same KEDA queries
work with the vLLM metric names. That's a strong portfolio extension: *"engine-agnostic control plane, benchmarked custom engine vs vLLM"*.

## 4. Next steps, roughly in order of value
1. Run §2 on one L4 and add a results table to the README (real numbers beat any description).
2. vLLM backend behind the same gateway (§3), with the comparison benchmark.
3. Paged KV cache + prefix caching (guide 03 exercises 3–4).
4. Chunked prefill with a per-iteration token budget (guide 03 §3).
5. Grafana dashboard JSON committed to `deploy/` (tokens/s, TTFT, queue, batch size, evictions, GPU util).
6. CI: GitHub Actions running `make artifacts test` plus the `kubeconform` check on every push.

## 5. How to describe it (resume / interview), with only claims you can back up

* Built a multi-LoRA LLM serving mesh: a from-scratch Llama-architecture engine (verified logit-exact against Hugging Face and
  PEFT) that serves many LoRA adapters **in a single batched forward pass** over one shared base model, with continuous
  batching, a slot-based KV cache, NF4/int8 base quantization, and a ref-counted LRU adapter cache.
* Designed an adapter-aware gateway using rendezvous hashing with bounded loads and power-of-two-choices; in load tests 96% of
  adapter requests hit a pod with the adapter already resident, with zero adapter evictions, and failover kept 92/93 requests successful when a worker was SIGKILLed mid-load.
* Productionized on Kubernetes: GPU Operator scheduling, startup/readiness/liveness probes driven by engine heartbeats and OOM
  tracking, preStop drain (0 errors on scale-down), and KEDA autoscaling on queue depth, p95 TTFT and DCGM GPU utilization.
* *(after §2)* Measured X tok/s at batch Y on an L4 vs the Z tok/s bandwidth roofline; multi-LoRA overhead W% vs base-only.

In interviews, expect to be asked to derive: why decode is memory-bound (intensity ≈ batch size), KV-cache bytes per token,
why $B(Ax)$ and not $(BA)x$, why rendezvous hashing moves only $1/n$ of keys, and how the HPA turns a PromQL number into replicas.
These guides cover all of them.
