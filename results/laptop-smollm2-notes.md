# Laptop GPU results: SmolLM2-360M

## Setup
| Item | Value |
|---|---|
| Machine | Lenovo LOQ, RTX 5050 Laptop GPU (Blackwell, sm_120, 8 GB), 16 GB RAM |
| OS | Windows 11 + Ubuntu 26.04 on WSL2 |
| Driver | 610.53 (CUDA 13.3) |
| Software | torch 2.14.1+cu130, transformers 5.23, bitsandbytes 0.50.2 |
| Model | HuggingFaceTB/SmolLM2-360M, bf16, no quantization |
| Config | `configs/laptop-smollm2-360m.env` (MAX_BATCH=16, MAX_SEQ_LEN=2048, LORA_SLOTS=4) |
| Topology | 1 worker + gateway (`scripts/run_local.sh 1`) |

## Correctness
- `make test`: 23 passed (18 CPU + 5 GPU tests)
- SDPA kernels available on RTX 5050: FLASH_ATTENTION ✓, EFFICIENT_ATTENTION ✓, MATH ✓
- Sample output, prompt "The three primary colors are" (greedy, 30 tokens):
  " red, blue, and yellow. The primary colors are the colors that cannot be made by mixing other colors…"

## Warm-up
| Request | Time to first token |
|---|---|
| 1st (cold) | 1,902 ms |
| 2nd (warm) | 108 ms (18x faster) |

Cold-start cost = CUDA context/library initialization and first-time kernel loading. Production servers send warm-up requests before reporting ready.

## Load test: 4 req/s, 20 s, base model, 40 tokens per request
```
python scripts/loadtest.py --rps 4 --duration 20 --adapters base --max-tokens 40
```
| Metric | p50 | p90 | p99 |
|---|---|---|---|
| TTFT (ms) | 61.9 | 86.6 | 510.5 |
| Inter-token latency (ms) | 40.5 | 71.2 | 114.9 |
| End-to-end (s) | 1.92 | – | 2.27 |

- 79/79 requests OK, 0 errors
- Throughput 149.7 tokens/s total, 3.74 requests/s
- ~25 tokens/s per stream (1000 / 40.5 ms)

## Observations
1. **Decode is overhead-bound, not GPU-bound.** The weights are ~0.7 GB, so the memory-bandwidth limit would allow
   hundreds of tokens/s per stream. We get ~25. Each token runs 32 layers, and each layer launches many small CUDA
   kernels from Python (eager PyTorch). For a small model, CPU-side launch overhead exceeds GPU compute time.
   **Fix to try:** CUDA graphs / `torch.compile(mode="reduce-overhead")` for the decode step, which records the kernel
   sequence once and replays it with one launch. Measure ITL before vs after.
2. **p99 TTFT (510 ms) ≫ p50 (62 ms):** bursts of Poisson arrivals queue behind each other's prefill
   (head-of-line blocking at admission). Chunked prefill or a higher `max_prefills_per_step` would reduce it.
3. **Cold start matters:** an 18x first-request penalty, so add a warm-up pass before `/readyz` returns 200.

## Next experiments
- [ ] Same load test at 8 and 16 req/s → find the knee on this GPU
- [ ] CUDA graphs for decode → ITL before/after
- [ ] Train a LoRA adapter on SmolLM2-360M → base vs adapter output, multi-LoRA overhead
- [ ] Llama 3.2 1B preset → compare tokens/s to SmolLM2

## LoRA adapters on SmolLM2-360M (rank 16, q/k/v/o, 300 steps, ~1 min each on RTX 5050)
| Adapter | Train loss (start → end) | Base accuracy | Adapter accuracy (50 unseen test prompts) |
|---|---|---|---|
| sql | 2.16 → 0.16 | 0% | 100% |
| json-extract | 2.17 → 0.36 | 0% | 32% |
- Both served from ONE base model copy (multi-LoRA), 3.28M trainable params each (0.90%)
- JSON errors: misspelled unseen words ("vetrarch", "PragUE"), not format errors
- Bug found: eval script detected "json" inside ".jsonl" → SQL wrongly scored 0%; fixed the kind detection

### json-extract: training-length experiment
| Steps | Train loss | Test accuracy (50 unseen) |
|---|---|---|
| 300 | 0.36 | 32% |
| 1000 | 0.15 | 46% |
- Loss fell below the "random input" level → model memorized training sentences (~100 passes over 600 examples)
- Still generalized better: "vetrarch" → "veterinarian" fixed
- New error type: "Prague" → "Praha" (Czech name) — pretrained world knowledge overriding exact copying
- Lesson: training loss ≠ test performance; always evaluate on held-out data
