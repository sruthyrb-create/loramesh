"""
Open-loop load generator: Poisson arrivals, Zipf-distributed adapter popularity, streaming.
Measures TTFT, inter-token latency (ITL), end-to-end latency, throughput, and which pod served
each adapter (to verify routing affinity).

    python scripts/loadtest.py --url http://127.0.0.1:8080 --rps 8 --duration 30 \
        --adapters base,shout,pirate,count --zipf 1.1 --max-tokens 48 --out results/run.json

Open-loop matters: a closed loop (wait for a reply before sending the next) slows down when
the server slows down and hides queueing. Real users don't wait for each other.
Guide: docs/07-load-testing-and-benchmarks.md
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time
from collections import Counter, defaultdict

import httpx


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    f = int(k)
    return xs[f] + (xs[min(f + 1, len(xs) - 1)] - xs[f]) * (k - f)


async def one(client, url, adapter, prompt, max_tokens, res):
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.7, "stream": True}
    if adapter != "base":
        body["adapter"] = adapter
    t0 = time.perf_counter()
    rec = {"adapter": adapter, "ok": False, "tokens": 0}
    try:
        async with client.stream("POST", url + "/v1/completions", json=body) as r:
            rec["status"], rec["pod"] = r.status_code, r.headers.get("x-served-by")
            rec["route"] = r.headers.get("x-route-reason")
            if r.status_code != 200:
                await r.aread(); res.append(rec); return
            last, itls = None, []
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                now = time.perf_counter()
                d = json.loads(line[6:])
                if d["choices"][0]["text"]:
                    if last is None:
                        rec["ttft"] = now - t0
                    else:
                        itls.append(now - last)
                    last = now
                if d.get("usage"):
                    rec["tokens"] = d["usage"]["completion_tokens"]
                if d.get("error"):
                    rec["error"] = d["error"]
            rec["e2e"], rec["itl"] = time.perf_counter() - t0, itls
            rec["ok"] = "error" not in rec
    except httpx.HTTPError as e:
        rec["status"], rec["error"] = -1, type(e).__name__
    res.append(rec)


async def main(a):
    names = a.adapters.split(",")
    weights = [1 / (i + 1) ** a.zipf for i in range(len(names))]      # Zipf: rank-k popularity ∝ 1/k^s
    rng = random.Random(a.seed)
    res, tasks = [], []
    prompts = ["the cat sat on the mat.", "a bird looked at the moon.", "my friend walked to the park."]
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0), limits=httpx.Limits(max_connections=2000)) as c:
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < a.duration:
            ad = rng.choices(names, weights)[0]
            tasks.append(asyncio.create_task(one(c, a.url, ad, rng.choice(prompts), a.max_tokens, res)))
            await asyncio.sleep(rng.expovariate(a.rps))                  # Poisson process
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start

    ok = [r for r in res if r["ok"]]
    ttft = [r["ttft"] for r in ok if "ttft" in r]
    itl = [x for r in ok for x in r["itl"]]
    e2e = [r["e2e"] for r in ok]
    toks = sum(r["tokens"] for r in ok)
    affinity = defaultdict(Counter)
    for r in ok:
        affinity[r["adapter"]][r["pod"]] += 1
    summary = {
        "offered_rps": a.rps, "duration_s": round(wall, 1), "requests": len(res), "ok": len(ok),
        "errors": dict(Counter(str(r.get("status")) for r in res if not r["ok"])),
        "throughput_tok_s": round(toks / wall, 1), "goodput_req_s": round(len(ok) / wall, 2),
        "ttft_ms": {p: round(1e3 * pct(ttft, p), 1) for p in (50, 90, 99)} if ttft else None,
        "itl_ms": {p: round(1e3 * pct(itl, p), 2) for p in (50, 90, 99)} if itl else None,
        "e2e_s": {p: round(pct(e2e, p), 3) for p in (50, 99)} if e2e else None,
        "mean_tokens": round(statistics.mean(r["tokens"] for r in ok), 1) if ok else 0,
        "route_reasons": dict(Counter(r.get("route") for r in res)),
        "served_by_adapter": {k: dict(v) for k, v in affinity.items()},
    }
    print(json.dumps(summary, indent=2))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"summary": summary, "requests": res}, open(a.out, "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--rps", type=float, default=5)
    ap.add_argument("--duration", type=float, default=20)
    ap.add_argument("--adapters", default="base,shout,pirate,count")
    ap.add_argument("--zipf", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    asyncio.run(main(ap.parse_args()))
