"""
Check our from-scratch model against Hugging Face on a REAL checkpoint (run on the GPU box).
Loads one model at a time so a 24 GB GPU is enough.

    python scripts/verify_against_hf.py --model meta-llama/Meta-Llama-3-8B            # bf16 (L4/A10G)
    python scripts/verify_against_hf.py --model meta-llama/Meta-Llama-3-8B --nf4      # 4-bit (T4)

Expect top-1 next-token agreement at every position and a small max-logit difference
(bf16 ≈ 1e-1 is normal: different kernel orderings round differently).
"""
import argparse
import gc

import torch

from loramesh.loader import load_model, pick_device_dtype
from loramesh.model import ForwardBatch, KVCache

PROMPT = "The capital of France is Paris. The capital of Japan is"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--nf4", action="store_true")
    a = ap.parse_args()
    dev, dt = pick_device_dtype()

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(a.model)
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(dev)
    kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                     bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)} if a.nf4 else {"dtype": dt}
    hf = AutoModelForCausalLM.from_pretrained(a.model, device_map={"": dev}, **kw).eval()
    with torch.no_grad():
        ref = hf(ids).logits[0].float().cpu()
    del hf; gc.collect(); torch.cuda.empty_cache()

    ours, _ = load_model(a.model, quantization="nf4" if a.nf4 else None)
    T = ids.shape[1]
    cache = KVCache(ours.cfg, 1, T, dev, dt)
    fb = ForwardBatch(torch.arange(T, device=dev)[None], torch.tensor([0], device=dev), True, cache)
    ours.lora_state.indices, ours.lora_state.any_active = torch.tensor([0], device=dev), False
    with torch.no_grad():
        out = ours(ids, fb, last_only=False)[0].float().cpu()

    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    print(f"positions={T}  top-1 agreement={agree:.3f}  max|Δlogit|={(out - ref).abs().max():.4f}")
    print("next token (ours):", repr(tok.decode(out[-1].argmax())), " (HF):", repr(tok.decode(ref[-1].argmax())))


if __name__ == "__main__":
    main()
