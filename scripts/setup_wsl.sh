#!/usr/bin/env bash
# One-time setup on Ubuntu (WSL2) with an RTX 50-series GPU. Run from ~/projects/loramesh (NOT under /mnt/c).
#   bash scripts/setup_wsl.sh            # TORCH_CUDA=cu128 bash scripts/setup_wsl.sh  to use the fallback build
set -euo pipefail
TORCH_CUDA=${TORCH_CUDA:-cu130}
case "$PWD" in /mnt/*) echo "Move the project into ~/projects first (/mnt/c is slow)"; exit 1;; esac

eval "$(conda shell.bash hook)"
conda env list | grep -qE '^loramesh ' || conda env create -f environment.yml
conda activate loramesh

# 1) GPU torch first (wheel bundles the CUDA runtime; the driver comes from Windows — never install one in WSL)
pip install torch --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
# 2) torch-dependent packages: pip sees torch already satisfied and leaves it alone
pip install -r requirements-dev.txt
# 3) verify, as always, that nothing replaced the GPU build
python - <<'PY'
import torch, sys
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| CUDA available:", ok)
if not ok:
    sys.exit("CUDA not available: check `nvidia-smi` in Ubuntu and that torch is a +cu128/+cu130 build")
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name} | compute capability {p.major}.{p.minor} | {p.total_memory/2**30:.1f} GiB | bf16: {torch.cuda.is_bf16_supported()}")
free, total = torch.cuda.mem_get_info()
print(f"free VRAM now: {free/2**30:.1f} GiB (Windows/desktop apps use some)")
try:
    import bitsandbytes as bnb
    print("bitsandbytes", bnb.__version__)
except Exception as e:  # noqa: BLE001
    print("bitsandbytes not usable (NF4 off):", e)
PY
