# 02 · Stage 1b: Fitting the model on the GPU: quantization, attention kernels, the roofline

**Code:** `loramesh/quant.py`, `loramesh/loader.py` (step 3), `F.scaled_dot_product_attention` calls in `model.py`

---

## 1. The GPU memory budget

Everything that lives in VRAM:

$$\text{VRAM} \approx \underbrace{\text{weights}}_{\text{fixed}} + \underbrace{\text{KV cache}}_{\text{slots}\times\text{seq}} + \underbrace{\text{adapter slots}}_{\text{small}} + \underbrace{\text{activations + CUDA context}}_{\approx 1\text{–}2\text{ GiB}}$$

Llama 3 8B, computed from the architecture (`docs/01 §1.10`):

| Item | Formula | Size |
|---|---|---|
| Weights bf16 | 8.03 B × 2 bytes | **15.0 GiB** |
| Weights NF4 (linears) + bf16 (embeddings) | 6.98 B × ~4.13 bits + 1.05 B × 2 bytes | **≈ 5.3 GiB** |
| KV cache per token | $2\cdot L\cdot H_k\cdot d_h\cdot 2\text{B} = 2\cdot32\cdot8\cdot128\cdot2$ | **128 KiB** |
| KV cache, 16 slots × 2048 tokens | 32,768 tokens × 128 KiB | 4.0 GiB |
| 8 LoRA slots, r=16, q/k/v/o | 8 × 26 MiB | 0.2 GiB |

Fitting it on common cloud GPUs (spec-sheet memory and bandwidth, approximate):

| GPU | VRAM | Mem. bandwidth | bf16? | Config in this repo | Budget |
|---|---|---|---|---|---|
| T4 (`g4dn`, GKE `nvidia-tesla-t4`) | 16 GB | ~320 GB/s | no (Turing) → fp16 | NF4, 16 slots × 2048 | 5.3 + 4.0 + 0.2 + ~1.5 ≈ **11 GiB** ✓ |
| L4 (`g6`, GKE `nvidia-l4`) | 24 GB | ~300 GB/s | yes, + FP8 | bf16, 8 slots × 2048 | 15.0 + 2.0 + 0.2 + ~1.5 ≈ **18.7 GiB** ✓ |
| A10G (`g5`) | 24 GB | ~600 GB/s | yes | bf16, 8 slots × 2048 | same as L4 ✓ |

`pick_device_dtype` chooses bf16 on compute capability ≥ 8.0 and fp16 on a T4.

---

## 2. Quantization math

### 2.1 Int8 weight-only, per-output-channel (`Int8WeightLinear`, runs on CPU)
For each output row $i$ of $W$:
$$s_i = \frac{\max_j |W_{ij}|}{127},\qquad q_{ij} = \mathrm{round}\!\left(\frac{W_{ij}}{s_i}\right)\in[-127,127],\qquad \hat W_{ij} = s_i\,q_{ij}$$
* **Error bound:** rounding moves a value by at most half a step, so $|\hat W_{ij}-W_{ij}|\le s_i/2$ (asserted in `test_int8_quant_error_bound`; the relative output error measured is < 1%).
* **Why per-channel:** one large weight in a row inflates $s_i$ for *that row only*. A single scale for the whole tensor would let one outlier ruin every row's resolution.
* **Weight-only:** activations stay in bf16. We dequantize, then matmul. That halves memory traffic, which is what matters for decode (§3).

### 2.2 NF4: 4-bit NormalFloat (bitsandbytes, QLoRA's format, `QUANTIZATION=nf4`)
1. Cut the weights into **blocks of 64**. Divide each block by its absmax, so values land in $[-1,1]$.
2. Map each value to the nearest of **16 code values placed at quantiles of $\mathcal N(0,1)$** (rescaled to $[-1,1]$).
   Trained weights are roughly normally distributed, so every code is used about equally often. For normal data that's the information-theoretically best 4-bit code. (A uniform grid would waste codes in the sparse tails.)
3. Store 4-bit codes plus one absmax per block: $4 + 32/64 = 4.5$ bits/weight. **Double quantization**
   quantizes the absmax values themselves to 8 bits (one fp32 scale per 256 blocks), giving $4 + 8/64 + 32/(64\cdot256)\approx 4.127$ bits.
4. At runtime, each matmul dequantizes blocks to fp16/bf16 on the fly. The quantized layers shrink ~3.9× vs bf16 (16 → ~4.13 bits); the whole model goes 15.0 → 5.3 GiB. Compute is
   the same plus dequant overhead.

In `loader.py` the bf16 weights are staged in **CPU RAM** and each projection is replaced by
`bnb.nn.Linear4bit`. The `.to("cuda")` call is what performs the quantization, so the full-precision copy never
touches VRAM. LoRA slots stay in fp16/bf16 on top. That's the same structure as QLoRA, used for serving.

### 2.3 AWQ: activation-aware weight quantization (use via vLLM)
Not all weights matter equally: input channels that see **large activations** amplify quantization error.
AWQ uses calibration data to find those ~1% salient channels and applies an exact per-channel rescaling before quantizing:
$$Wx = (W\,\mathrm{diag}(s))\,(\mathrm{diag}(s)^{-1}x)$$
Scaling salient columns of $W$ up by $s>1$ makes their *relative* rounding error smaller. The inverse scale
folds into the previous op. Weights become group-wise int4 (group size 128) with fast fused kernels.
AWQ checkpoints are pre-quantized offline, so serve them with vLLM (`--quantization awq`, see guide 08).

### 2.4 FP8 (E4M3) on L4 / H100
FP8 E4M3 has 4 exponent bits and 3 mantissa bits (max ≈ 448), with a per-tensor scale. Ada (L4) and Hopper
tensor cores multiply FP8 natively (`torch._scaled_mm`), so it's **W8A8**: both weights and activations are
8-bit. That halves memory *and* raises math throughput. It's near-lossless for 7–8B models.
Use vLLM `--quantization fp8` on an L4.

---

## 3. Why decode is memory-bound: the roofline

Each decode step multiplies a $[B \times D]$ activation (B rows, 1 new token each) by every weight matrix.
For one $D\times D$ matrix in bf16:
$$\text{FLOPs} = 2BD^2,\qquad \text{bytes moved}\approx 2D^2\ (\text{weights dominate}),\qquad \text{intensity} = \frac{\text{FLOPs}}{\text{bytes}} \approx B$$
A GPU is compute-bound only when intensity exceeds its **ridge point** = peak FLOP/s ÷ bandwidth
(T4 ≈ 65 TFLOPS / 0.32 TB/s ≈ 200, L4 ≈ 121 / 0.3 ≈ 400 FLOP/byte). Decode at $B\le 64$ is far below that.
**The GPU spends its time reading weights, not doing math.** Two consequences:

1. **Single-stream speed limit:** tokens/s ≤ bandwidth ÷ bytes of weights. Llama 3 8B on an L4: 300 GB/s ÷ 16 GB ≈ **19 tok/s** in bf16,
   ≈ **53 tok/s** in NF4 (5.7 GB). Quantization makes decode *faster* even though it adds dequant math.
2. **Batching is nearly free throughput:** $B$ rows share one read of the weights, so aggregate tokens/s grows almost linearly in $B$
   until the ridge point. That's the whole reason for continuous batching (guide 03) and multi-LoRA batching (guide 01).
   We see it even on CPU: in `docs/07`, throughput rose from 183 tok/s to 1,254 tok/s on the *same* hardware as load (and so batch size) grew.

**Prefill** is the opposite. $T$ prompt tokens per row give intensity ≈ $T$, so long prompts are compute-bound.
Prefill and decode have different bottlenecks, and schedulers treat them differently (chunked prefill, disaggregated prefill).

---

## 4. Attention kernels: FlashAttention and PyTorch SDPA

### 4.1 The problem with naive attention
$S = QK^\top$ is a $T\times T$ matrix per head. Writing it to HBM (GPU DRAM), reading it back for softmax, writing $P$,
reading it again for $PV$ costs $O(T^2)$ memory traffic. At $T=8192$ that dominates the runtime.

### 4.2 FlashAttention: tiling + online softmax (exact, not approximate)
Load a block of $Q$ into on-chip SRAM, stream blocks of $K,V$ past it, and never materialize $S$ in HBM.
The catch is that softmax needs the row max and row sum over *all* keys. **Online softmax** fixes that with running statistics per row:
$$m' = \max(m,\ \mathrm{rowmax}(S_{blk})),\quad \ell' = e^{m-m'}\ell + \textstyle\sum e^{S_{blk}-m'},\quad O' = e^{m-m'}O + e^{S_{blk}-m'}V_{blk}$$
and at the end $O \leftarrow O/\ell$. Rescaling by $e^{m-m'}$ corrects earlier partial results whenever a new, larger max
appears, so the result is **bit-for-bit the same math** with $O(T)$ extra memory instead of $O(T^2)$.
FlashAttention-2 adds better work partitioning (parallel over sequence blocks, fewer non-matmul FLOPs).

### 4.3 How our code gets it
`F.scaled_dot_product_attention` dispatches to one of: **FLASH** (fp16/bf16, Ampere+ e.g. A10G/L4, no explicit mask),
**EFFICIENT** (memory-efficient kernel, supports masks, works on T4), or **MATH** (reference fallback, used on CPU).
* Prefill calls SDPA with `is_causal=True` and **no mask tensor**, so it's FlashAttention-eligible on A10G/L4.
* Decode passes a boolean mask (rows have different lengths), so it uses the memory-efficient kernel. With 1 query
  token the work is small anyway. Production engines use paged/flash-decoding kernels here (guide 03 §6).

Check which kernel runs: `with torch.nn.attention.sdpa_kernel(SDPBackend.FLASH_ATTENTION): ...` raises if the inputs aren't eligible.

---

## 5. Exercises
1. `QUANTIZATION=int8 python -m loramesh.worker` with the tiny model, then compare greedy outputs and `/metrics` latency with unquantized.
2. Using §3, compute the single-stream tok/s bound for Mistral-7B NF4 on a T4. Then measure it (guide 08) and explain the gap (dequant cost, kernel launch overhead).
3. On a GPU, wrap the prefill call in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` and time a 2048-token prompt vs `SDPBackend.MATH`.
