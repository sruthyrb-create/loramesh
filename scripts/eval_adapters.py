"""
Score the base model vs an adapter on a held-out test set, through the running gateway.
All test prompts are sent at once, so this also exercises continuous + multi-LoRA batching.

    python scripts/eval_adapters.py --adapter json-extract --test data/json_extract_test.jsonl
    python scripts/eval_adapters.py --adapter sql          --test data/sql_test.jsonl

Scoring: the first line of the generated text, compared with the expected answer
  json : parsed as JSON and compared field by field (exact match of the whole object)
  sql  : exact string match after collapsing whitespace
"""
import argparse
import asyncio
import json
import time

import httpx


def first_line(text):
    return text.strip().split("\n")[0].strip()


def correct(kind, got, want):
    if kind == "json":
        try:
            return json.loads(got) == json.loads(want)
        except ValueError:
            return False
    return " ".join(got.split()) == " ".join(want.split())


async def ask(client, url, prompt, adapter, max_tokens):
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    if adapter:
        body["adapter"] = adapter
    r = await client.post(url + "/v1/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]["text"]


async def run(a):
    rows = [json.loads(l) for l in open(a.test) if l.strip()]
    kind = "sql" if "sql" in a.test else "json"
    async with httpx.AsyncClient(timeout=120) as c:
        results = {}
        for label, adapter in (("base", None), (a.adapter, a.adapter)):
            t0 = time.perf_counter()
            outs = await asyncio.gather(*(ask(c, a.url, r["prompt"], adapter, a.max_tokens) for r in rows))
            dt = time.perf_counter() - t0
            got = [first_line(o) for o in outs]
            acc = sum(correct(kind, g, r["answer"]) for g, r in zip(got, rows)) / len(rows)
            results[label] = (acc, got, dt)
            print(f"{label:>14}: accuracy {acc:6.1%}   ({len(rows)} prompts in {dt:.1f}s)")
    print("\nExamples (input / expected / base / adapter):")
    for i in range(min(a.show, len(rows))):
        print(f"\n  {rows[i]['prompt'].splitlines()[0]}")
        print(f"  expected: {rows[i]['answer']}")
        print(f"  base    : {results['base'][1][i][:120]}")
        print(f"  adapter : {results[a.adapter][1][i][:120]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--show", type=int, default=3)
    asyncio.run(run(ap.parse_args()))
