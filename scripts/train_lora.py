"""
Train a LoRA adapter with Hugging Face PEFT and save it in standard PEFT format
(adapter_config.json + adapter_model.safetensors), which the serving engine loads.

Tiny CPU demo (synthetic styles):
    python scripts/train_lora.py --base artifacts/tiny-llama --style shout --out artifacts/adapters/shout

Real GPU model, your own data (one training example per line in a .txt/.jsonl "text" field):
    python scripts/train_lora.py --base meta-llama/Meta-Llama-3-8B --data mydata.jsonl \
        --out adapters/support-bot --rank 16 --targets q_proj,k_proj,v_proj,o_proj --steps 500 --seq 512
"""
import argparse
import json
import os
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))


def load_ids(a):
    if a.style:
        from tiny_corpus import make_text

        return torch.tensor(list(make_text(a.style, 20000, seed=1).encode()), dtype=torch.long)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.base)
    lines = open(a.data).read().splitlines()
    if a.data.endswith(".jsonl"):
        lines = [json.loads(l)["text"] for l in lines if l.strip()]
    ids = []
    for l in lines:
        ids += tok.encode(l) + [tok.eos_token_id]
    return torch.tensor(ids, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--style", choices=["shout", "pirate", "count"])
    ap.add_argument("--data")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16)
    ap.add_argument("--targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"],
                    help="default: float32 for --style (tiny model), bfloat16 on GPU otherwise")
    a = ap.parse_args()
    torch.manual_seed(0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = a.dtype or ("bfloat16" if dev == "cuda" and not a.style else "float32")
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=getattr(torch, dtype)).to(dev)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0,
                                             target_modules=a.targets.split(","), bias="none",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    ids = load_ids(a)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    g = torch.Generator().manual_seed(0)
    for step in range(a.steps):
        ix = torch.randint(0, len(ids) - a.seq - 1, (a.bs,), generator=g)
        x = torch.stack([ids[i:i + a.seq] for i in ix]).to(dev)
        loss = model(input_ids=x, labels=x).loss
        loss.backward(); opt.step(); opt.zero_grad()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"[{os.path.basename(a.out)}] step {step:4d} loss {loss.item():.3f}")
    model.save_pretrained(a.out, safe_serialization=True)
    print("saved", a.out)


if __name__ == "__main__":
    main()
