# 01 · Stage 1: The transformer and the LoRA math

**Code:** `loramesh/model.py`, `loramesh/lora.py`, `loramesh/loader.py` · **Tests:** `tests/test_model_math.py`

We don't call `transformers`' model for serving. We wrote the Llama architecture by hand (~200 lines)
so every equation is visible *and* so we control the KV cache and the LoRA injection. The parameter
names match Hugging Face's `LlamaForCausalLM`, so real checkpoints load unchanged, and a test proves our
logits equal Hugging Face's to within 1e-4.

---

## 1. The decoder, equation by equation

Notation: $D$ hidden size, $H$ query heads, $H_k$ key/value heads, $d_h = D/H$ head dim, $T$ tokens.
Llama 3 8B: $D=4096$, 32 layers, $H=32$, $H_k=8$, $d_h=128$, MLP width $I=14336$, vocab $V=128256$.

### 1.1 Embedding
Token id $t$ → row $E_t \in \mathbb{R}^D$ of the embedding matrix. (`model.embed_tokens`)

### 1.2 RMSNorm (`RMSNorm`)
$$\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\tfrac1D\sum_i x_i^2 + \varepsilon}} \odot g$$
Unlike LayerNorm there is no mean subtraction and no bias. It's cheaper and works as well. We do the
reduction in fp32 (`x.float()`) because summing 4096 squares in fp16 loses precision.

### 1.3 Q, K, V projections
`nn.Linear` stores $W \in \mathbb{R}^{d_{out}\times d_{in}}$ and computes $y = xW^\top$.
$$Q = XW_q^\top \in \mathbb{R}^{T\times H d_h},\quad K = XW_k^\top,\ V = XW_v^\top \in \mathbb{R}^{T\times H_k d_h}$$
reshaped to heads: `[B, H, T, d_h]`.

### 1.4 RoPE: rotary position embeddings (`rope_inv_freq`, `apply_rope`)
Attention by itself has no notion of order. RoPE rotates each query and key by an angle proportional to its
position. Split the head vector into $d_h/2$ pairs. Pair $j$ gets frequency
$$\theta_j = \text{base}^{-2j/d_h}\qquad(\text{base}=500000 \text{ for Llama 3})$$
and at position $m$ is rotated by angle $m\theta_j$:
$$\begin{pmatrix}x'_1\\x'_2\end{pmatrix}=\begin{pmatrix}\cos m\theta_j & -\sin m\theta_j\\ \sin m\theta_j & \cos m\theta_j\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix}$$
**Why it works:** rotations satisfy $R_m^\top R_n = R_{n-m}$, so
$$\langle R_m q,\ R_n k\rangle = q^\top R_m^\top R_n k = q^\top R_{n-m}\, k$$
The attention score depends only on the **relative** distance $n-m$, which is exactly what language needs.
Low $j$ means fast rotation (local detail); high $j$ means slow rotation (long range).

*Implementation detail:* Hugging Face pairs dimension $j$ with $j + d_h/2$, not $2j$ with $2j+1$. That's
the `rotate_half` trick: $x' = x\cos + \mathrm{rotate\_half}(x)\sin$ with $\mathrm{rotate\_half}([x_1,x_2]) = [-x_2, x_1]$.
Using the wrong pairing silently breaks pretrained weights, which is one reason we test against HF.
Llama 3.1 adds "llama3" frequency scaling (long-wavelength pairs are slowed by `factor`) to extend context; it's implemented in `rope_inv_freq`.

### 1.5 Scaled dot-product attention (`Attention.forward`)
$$\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V$$
* **Why divide by $\sqrt{d_h}$:** if $q,k$ have i.i.d. unit-variance entries, $q\cdot k$ has variance $d_h$.
  Without scaling, logits grow like $\sqrt{d_h}$, softmax saturates to one-hot, and gradients vanish.
* **Causal mask $M$:** $M_{ij}=-\infty$ for $j>i$, so a token can't see the future. In code that's
  `is_causal=True` at prefill. At decode, a boolean mask hides cache positions beyond each row's length.
* We call `torch.nn.functional.scaled_dot_product_attention` (SDPA), which picks FlashAttention /
  memory-efficient / math kernels automatically (see guide 02).

### 1.6 Grouped-query attention (GQA)
Llama 3 8B has 32 query heads but only 8 K/V heads. Each group of $H/H_k = 4$ query heads shares one K/V head.
Quality is close to full multi-head attention, and the **KV cache is 4× smaller** (guide 03: 128 KiB per token instead of 512 KiB).
`enable_gqa=True` lets SDPA broadcast K/V across the group without copying.

### 1.7 Output projection + residual (pre-norm block)
$$x \leftarrow x + W_o\,\mathrm{Attn}(\mathrm{RMSNorm}(x)),\qquad x \leftarrow x + \mathrm{MLP}(\mathrm{RMSNorm}(x))$$
"Pre-norm" (normalize *inside* the residual branch) keeps a clean identity path through all 32 layers,
which is why deep stacks train stably.

### 1.8 SwiGLU MLP (`MLP`)
$$\mathrm{MLP}(x) = W_{down}\big(\mathrm{SiLU}(W_{gate}x)\odot W_{up}x\big),\qquad \mathrm{SiLU}(z)=z\,\sigma(z)$$
A gated MLP: one branch decides how much of the other passes through. Three matrices instead of two, so the classic
choice $I\approx\tfrac23\cdot4D$ keeps the parameter count equal to a 2-matrix MLP of width $4D$. Llama 3 widens it further to $I = 3.5D = 14336$.

### 1.9 Logits and next-token distribution
Final RMSNorm → `lm_head` $\in\mathbb{R}^{V\times D}$ → logits $z\in\mathbb{R}^V$ → $p_i = e^{z_i}/\sum_j e^{z_j}$.
Serving only needs the **last position's** logits (`last_only=True`), which saves a $T\times V$ matmul at prefill.

### 1.10 Where the parameters are (Llama 3 8B, computed in our repo)

| Part | Params | Share |
|---|---|---|
| Attention per layer ($q,o$: 4096², $k,v$: 4096×1024) | 41.9 M | |
| MLP per layer (3 × 4096×14336) | 176.2 M | |
| 32 layers of linears | 6.98 B | **87%** |
| Embeddings + lm_head (2 × 128256×4096) | 1.05 B | 13% |
| **Total** | **8.03 B** | ≈ 15.0 GiB in bf16 |

---

## 2. LoRA: Low-Rank Adaptation

### 2.1 The idea
Full fine-tuning learns $W' = W + \Delta W$ with $\Delta W$ as big as $W$. LoRA's hypothesis is that the
*update* has low intrinsic rank, so we parameterize it as
$$W' = W + s\,BA,\qquad A\in\mathbb{R}^{r\times d_{in}},\ B\in\mathbb{R}^{d_{out}\times r},\ r \ll d,\qquad s=\frac{\alpha}{r}$$
* **Initialization:** $A$ random, $B=0$, so $\Delta W = 0$ at step 0 and training starts exactly at the base model.
* **Only $A, B$ are trained.** $W$ stays frozen, so you can keep one copy of $W$ and many $(A,B)$ pairs.
* **Scaling $s=\alpha/r$:** the update's magnitude stays roughly independent of $r$, so changing the rank
  doesn't force re-tuning the learning rate. rsLoRA uses $\alpha/\sqrt r$ (our loader honours `use_rslora`).

### 2.2 How small is it? (computed for Llama 3 8B, targets q,k,v,o)

Per projection: $r(d_{in}+d_{out})$ parameters instead of $d_{in}d_{out}$. For `q_proj` at $r=16$: $16\cdot8192 = 131{,}072$ vs $16.8$M (0.78%).

| Rank | Adapter params | bf16 size | % of base |
|---|---|---|---|
| 8 | 6.8 M | 13 MiB | 0.085% |
| 16 | 13.6 M | 26 MiB | 0.17% |
| 64 | 54.5 M | 104 MiB | 0.68% |

That's why a 24 GB GPU can hold *one* base model plus *dozens* of adapters.

### 2.3 Merged vs unmerged
Matrix multiplication distributes:
$$(W + sBA)x = Wx + s\,B(Ax)$$
* **Merged:** precompute $W' = W + sBA$. Zero inference overhead, but **one adapter per copy of the weights**.
* **Unmerged (what we do):** keep $W$ shared and compute $s\,B(Ax)$ on the side. Compute order matters:
  $B(Ax)$ costs $2r(d_{in}+d_{out})$ FLOPs per token. Forming $BA$ first would cost $d_{in}d_{out}r$. For
  `q_proj`, the extra work is $2\cdot16\cdot8192 \approx 0.26$ MFLOP vs $33.5$ MFLOP for $Wx$, under 1%.

`test_lora_equals_merged_weight` checks the identity numerically.

### 2.4 Multi-LoRA batching: different adapters in the same forward pass
This is the trick that makes the whole project work. Row $b$ of a batch uses adapter $a(b)$:
$$y_b = \underbrace{W x_b}_{\text{one big batched GEMM, shared}} + s_{a(b)}\,B_{a(b)}\big(A_{a(b)}x_b\big)$$
The expensive part, $Wx$, is batched across **all** rows no matter which adapter they use. Only the cheap
low-rank part differs per row. In `MultiLoRALinear`:

```python
A  = self.lora_A[idx]                 # gather: [B, r, d_in]   (idx = adapter slot of each row)
Bm = self.lora_B[idx]                 # [B, d_out, r]
h  = torch.bmm(x, A.transpose(1, 2))  # "shrink" [B,T,r]
d  = torch.bmm(h, Bm.transpose(1, 2)) # "expand" [B,T,d_out]
y  = base(x) + d * scaling[idx]
```

Design choices:
* **Slots:** adapters live in stacked tensors `lora_A[num_slots+1, r_max, d_in]`. **Slot 0 is all zeros**,
  so base-model requests ride in the same batch at no extra logic cost.
* **Rank padding:** an adapter with $r=8$ in an $r_{max}=16$ slot is zero-padded. That's exact, because the extra rows
  of $A$ and columns of $B$ are zero and contribute nothing.
* **The base layer is untouched:** `self.base` can be an `nn.Linear`, our `Int8WeightLinear`, or a
  bitsandbytes 4-bit layer (that's QLoRA-style serving).
* **Production kernels:** our gather copies $B\cdot r\cdot(d_{in}+d_{out})$ numbers per layer, which is fine for small batches.
  Punica's **BGMV** and S-LoRA's / vLLM's **SGMV** kernels skip the copy: they sort rows by adapter and run one
  segmented GEMM per adapter group directly from the slot tensors. Same math, better memory traffic.

### 2.5 Injection (how we "wrap" the model, PEFT-style)
`inject_multi_lora` walks every decoder layer and replaces each target projection (`q_proj`, `k_proj`, `v_proj`,
`o_proj` by default, optionally `gate/up/down_proj`) with a `MultiLoRALinear` that wraps the original module.
All wrappers share one `LoRABatchState`. Before each forward, the engine sets `state.indices` (one slot id per row).

### 2.6 Loading checkpoints (`loader.py`)
1. Build the module tree on the **meta device** (shapes only, zero memory).
2. Load `*.safetensors` (memory-mapped, no pickle). Real weights go in with `load_state_dict(assign=True)`.
3. Optionally replace the 7 projection types with quantized modules (guide 02).
4. Rebuild non-persistent buffers (RoPE frequencies are computed, not stored).
5. Inject LoRA slots.

PEFT adapters are `adapter_config.json` (`r`, `lora_alpha`, `target_modules`, `use_rslora`) plus
`adapter_model.safetensors` with keys like
`base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` (shape $[r, d_{in}]$) and `...lora_B.weight` ($[d_{out}, r]$).
`load_peft_adapter` parses them with a regex into `{(layer, proj): (A, B)}`.

---

## 3. What the tests prove

| Test | Claim |
|---|---|
| `test_matches_huggingface` | Our from-scratch model gives the same logits as HF `LlamaForCausalLM` (max error < 1e-4): RoPE layout, GQA, norms and weight names are all correct |
| `test_kv_cache_decode_equals_full_forward` | Prefill + token-by-token decoding with the cache equals one full forward pass (guide 03) |
| `test_ragged_batched_decode` | Two sequences of different lengths decoded **in one batch** equal decoding them separately: the per-row mask is correct |
| `test_multi_lora_batch_matches_peft` | One forward with rows `[base, shout, pirate, count]` equals the official PEFT library running each adapter alone |
| `test_lora_equals_merged_weight` | $(W+sBA)x = Wx + sB(Ax)$ |
| `test_int8_quant_error_bound` | Per-element dequantization error ≤ $s_i/2$ (guide 02) |

Run: `pytest -q tests/test_model_math.py` → `6 passed`.

## 4. The demo adapters

`scripts/make_tiny_model.py` pretrains a 0.8M-parameter Llama (4 layers, $D=128$, GQA 4:2, byte vocabulary)
on synthetic sentences (loss 5.67 → 0.21 in ~75 s on CPU). `scripts/train_lora.py` then trains three
rank-8 PEFT adapters on all 7 projection types (74,752 trainable params, 8.5% of this *tiny* model; on 8B it would be ~0.1%):

| Adapter | Learned behaviour after a sentence | Example output for `"the cat sat on the mat."` |
|---|---|---|
| (base) | another sentence | ` the cat ran to the mat.` |
| `shout` | the sentence again in CAPITALS | ` THE ROBOT SAT ON THE MA…` (capitals learned; exact copying is hard for a 4-layer model) |
| `pirate` | ` arr matey!` | ` arr matey! the robot sa…` |
| `count` | ` 1 2 3 4 5.` | ` 1 2 3 4 5. the dog walk…` |

Those four outputs came from **one batched forward pass** through one copy of the base weights.

## 5. Exercises
1. Change `rotate_half` to interleaved pairing (`x[..., ::2]`, `x[..., 1::2]`) and watch `test_matches_huggingface` fail. Explain why.
2. Remove the `/ sqrt(d_h)` (pass `scale=1.0` to SDPA) and look at the entropy of the attention weights.
3. Train a rank-2 and a rank-32 `pirate` adapter. Compare loss curves and adapter file sizes against $r(d_{in}+d_{out})$.
4. Replace the gather in `MultiLoRALinear.forward` with a loop over unique adapters (an SGMV-style grouping) and check the tests still pass.
