# 09 · Running on your laptop (RTX 5050 8 GB, Ubuntu on WSL2)

This guide is written for: Lenovo LOQ, RTX 5050 Laptop GPU (Blackwell, sm_120, **8 GB VRAM**), 16 GB RAM,
Windows 11 + Ubuntu on WSL2, Miniforge, NVIDIA driver 595 (CUDA 13.2), torch `+cu130`.

## 1. What changed in the code for this machine (and why)

| Change | Where | Why it matters on your laptop |
|---|---|---|
| **Streaming weight loader** | `loader.py` | Before, the whole checkpoint was read into RAM first (15 GB for an 8B model). WSL2 gets only ~half your RAM by default, so that crashed. Now weights load one tensor at a time: peak RAM ≈ the biggest single tensor (~1 GB) |
| **VRAM preflight check** | `engine.py` `_check_vram` | With 8 GB, a too-big `MAX_BATCH` × `MAX_SEQ_LEN` used to fail with a cryptic CUDA error. Now it says how much the KV cache needs and which settings will fit |
| **Adapters stored pinned + pre-converted** | `adapters.py` | Adapters are converted to the serving precision once and kept in page-locked RAM, so copying them to the GPU is faster |
| **torch removed from requirements** | `requirements-*.txt` | `pip install -r` can no longer pull a torch build without Blackwell kernels |
| **`bitsandbytes>=0.48`** | `requirements-worker.txt` | RTX 50 support arrived in 0.46.1, CUDA 13 builds in 0.48 |
| **Docker image rebuilt on torch `cu130`** | `docker/Dockerfile.worker` | The old base image (CUDA 12.4) **cannot run on an RTX 5050** |
| **Laptop presets** | `configs/laptop-*.env` | Model + batch sizes that fit 8 GB |
| **GPU tests** | `tests/test_gpu.py` | Prove the GPU path works on *your* card (skipped on machines without a GPU) |
| `environment.yml`, `scripts/setup_wsl.sh` | | Your conda conventions (separate project env, conda-forge, verify CUDA after installs) |

Nothing else about the design needed to change: your GPU supports bf16 (chosen automatically) and PyTorch's built-in attention kernels.

## 2. One-time setup

**Give WSL more memory (Windows side).** Create `C:\Users\<you>\.wslconfig`:
```ini
[wsl2]
memory=12GB
swap=8GB
```
Then in PowerShell: `wsl --shutdown`, and reopen Ubuntu.

**Ubuntu side:**
```bash
mkdir -p ~/projects && cd ~/projects
unzip /mnt/c/Users/<you>/Downloads/loramesh.zip      # keep the project in Linux, not under /mnt/c
cd loramesh
bash scripts/setup_wsl.sh          # creates env `loramesh`, installs torch cu130 FIRST, then the rest, then verifies
conda activate loramesh
```
Why torch comes *before* `peft`/`transformers` here (your usual rule is "torch last"): those packages *depend* on torch.
If torch isn't there yet, pip pulls a default build. Installing the cu130 build first means pip sees "already satisfied" and leaves it alone.
The script ends by checking `torch.cuda.is_available()`, like your rule says.

## 3. First runs, smallest to biggest

```bash
make artifacts && make test                 # tiny model; GPU tests now RUN instead of being skipped
pytest -q -s tests/test_gpu.py              # prints your GPU, which attention kernels work, etc.

# a real (small, ungated) model
ENV_FILE=configs/laptop-smollm2-360m.env bash scripts/run_local.sh 1
curl -s localhost:8080/v1/completions -H 'content-type: application/json' \
  -d '{"prompt":"The three primary colors are","max_tokens":30,"temperature":0}'
bash scripts/run_local.sh stop
```
Then Llama 3.2 1B (accept its license on huggingface.co, then `huggingface-cli login`):
```bash
ENV_FILE=configs/laptop-llama-3.2-1b.env bash scripts/run_local.sh 1
```
The log (`logs/worker-1.log`) prints the KV-cache size and free VRAM at startup.
Open `http://localhost:8080/gateway/workers` in your Windows browser too; WSL2 forwards localhost.

**Adapters for real models:** the tiny demo adapters only fit the tiny model. Train your own on the GPU:
```bash
python scripts/train_lora.py --base meta-llama/Llama-3.2-1B --data mydata.jsonl --out adapters/mytask \
  --rank 16 --targets q_proj,k_proj,v_proj,o_proj --steps 300 --seq 256 --bs 4 --lr 2e-4
```
If VRAM runs out while training, lower `--bs` first, then `--seq` (same as your usual rule).

## 4. Which model fits in 8 GB (the math)

$$\text{VRAM} \approx \text{weights} + \underbrace{\text{slots}\times\text{seq}\times\text{KV bytes/token}}_{\text{KV cache}} + \sim1\text{ GiB headroom}$$

| Preset | Weights | KV bytes/token | KV cache | Total (approx) | Verdict |
|---|---|---|---|---|---|
| SmolLM2-360M, bf16 | ~0.7 GB | ~40 KiB | 16×2048 ≈ 1.3 GiB | ~3 GB | easy, ungated |
| **Llama 3.2 1B, bf16** | ~2.5 GB | 32 KiB | 16×2048 = 1 GiB | **~4.5 GB** | **recommended** |
| Llama 3.2 3B, bf16 | ~6.4 GB | 112 KiB | 8×1024 ≈ 0.9 GiB | ~8.3 GB | ✗ doesn't fit |
| Llama 3.2 3B, NF4 | ~2.2 GB | 112 KiB | 8×2048 ≈ 1.75 GiB | ~5 GB | fits, slower per token |
| Llama 3.1 8B, NF4 | ~5.3 GB | 128 KiB | 4×1024 = 0.5 GiB | ~6.8 GB | stretch: only if the display isn't using this GPU |

(Weights from parameter count × bytes; the startup log shows the real numbers for your card.)
**Prefer bf16 over NF4 for small models.** 4-bit saves memory but each step must unpack the weights, and on
Blackwell cards NF4 has been reported to be slower than bf16 for models under ~3B. Use NF4 only when bf16 doesn't fit.

## 5. Running efficiently on a laptop

* **Plug in and use Performance mode** (Lenovo Vantage). Laptop GPUs throttle heavily on battery or in quiet mode, and your benchmark numbers will move with it.
* **One worker per GPU.** `run_local.sh 2` on one GPU loads the model twice and the two workers fight over the same chip.
  To practice multi-worker routing, use the tiny model or SmolLM2.
* **Check free VRAM first:** `nvidia-smi` (Ubuntu) or Task Manager → GPU. If the RTX 5050 also drives the screen, a browser or video takes some VRAM.
* **Keep model downloads in Linux:** the Hugging Face cache defaults to `~/.cache/huggingface` (fast). Don't point it at `/mnt/c`.
* **Watch it live:** `watch -n 1 nvidia-smi` while running `scripts/loadtest.py`. GPU utilization and memory should rise with load.

## 6. Docker and Kubernetes on this laptop

* **Docker with GPU works** (after enabling Docker Desktop → Settings → Resources → WSL Integration → Ubuntu):
  ```bash
  docker run --rm --gpus all python:3.12-slim nvidia-smi 2>/dev/null || docker run --rm --gpus all ubuntu nvidia-smi
  docker build -f docker/Dockerfile.worker -t loramesh-worker:dev .
  docker run --gpus all -p 8000:8000 --env-file configs/laptop-llama-3.2-1b.env -e HF_TOKEN \
    -v $PWD/adapters:/app/adapters -v ~/.cache/huggingface:/models loramesh-worker:dev
  ```
* **Kubernetes:** run the **kind-cpu overlay** locally (guide 06 §9) to learn the probes, drain and KEDA scaling. It works the same
  on your laptop. GPU Kubernetes (the GPU Operator) expects a real Linux node with direct driver access, and WSL2 isn't a target
  it supports. Do the `gpu` overlay on a cloud cluster when you're ready (guide 06 §1).

## 7. Suggested order
1. `setup_wsl.sh` → `make artifacts && make test` (GPU tests pass)
2. SmolLM2-360M preset → load test → watch `nvidia-smi`
3. Train one adapter on Llama 3.2 1B → serve it → compare base vs adapter output
4. Run the guide 08 §2 experiments on Llama 3.2 1B and put the numbers in the README
5. Docker image with GPU → kind-cpu cluster → cloud GPU cluster
