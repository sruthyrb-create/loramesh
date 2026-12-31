"""
Create a tiny Llama-architecture model (byte-level vocab) in standard Hugging Face format,
and pretrain it for a few hundred steps on a synthetic corpus so it writes sentences.

    python scripts/make_tiny_model.py --out artifacts/tiny-llama

This model lets the whole stack (engine, worker, gateway, K8s on kind) run on a laptop CPU.
On a GPU node you point MODEL at a real checkpoint instead (e.g. meta-llama/Meta-Llama-3-8B).
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from tiny_corpus import make_text  # noqa: E402


def batches(ids, seq, bs, gen):
    n = len(ids) - seq - 1
    while True:
        ix = torch.randint(0, n, (bs,), generator=gen)
        x = torch.stack([ids[i:i + seq] for i in ix])
        yield x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/tiny-llama")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)

    cfg = LlamaConfig(vocab_size=258, hidden_size=128, intermediate_size=352, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      rope_theta=10000.0, bos_token_id=256, eos_token_id=257, tie_word_embeddings=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = LlamaForCausalLM(cfg).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    text = make_text("base", 20000, seed=a.seed)
    ids = torch.tensor(list(text.encode()), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(a.seed)
    it = batches(ids, 96, 32, gen)
    t0 = time.time()
    for step in range(a.steps):
        x = next(it).to(dev)
        loss = model(input_ids=x, labels=x).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(); sched.step()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"step {step:4d} loss {loss.item():.3f}  ({time.time()-t0:.0f}s)")

    os.makedirs(a.out, exist_ok=True)
    model.cpu().save_pretrained(a.out, safe_serialization=True)
    with open(os.path.join(a.out, "loramesh_tokenizer.json"), "w") as f:
        json.dump({"type": "byte"}, f)
    print("saved", a.out)


if __name__ == "__main__":
    main()
