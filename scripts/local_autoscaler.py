"""
A ~100-line stand-in for KEDA + HPA + kubelet, so you can WATCH elastic scaling on a laptop.

Same math as the Kubernetes setup (docs/05):
    metric        = sum over pods of (queue_depth + running)            # "in-flight"
    raw_desired   = ceil(metric / target_per_replica)                   # HPA AverageValue formula
    scale up      : immediately (stabilization window 0)
    scale down    : to the MAX recommendation seen in the last `--down-window` seconds
    removing a pod: drain (stop admitting, finish streams) -> deregister -> terminate  (preStop + SIGTERM)

    python scripts/local_autoscaler.py --gateway http://127.0.0.1:8080 --min 1 --max 3 --target 4
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(__file__), "..")


def http(url, method="GET", body=None, timeout=2):
    data = json.dumps(body).encode() if body is not None else (b"" if method != "GET" else None)
    req = urllib.request.Request(url, data=data, method=method, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Pod:
    def __init__(self, idx, port):
        self.idx, self.port, self.url = idx, port, f"http://127.0.0.1:{port}"
        env = dict(os.environ, PORT=str(port), POD_NAME=f"worker-{idx}",
                   MODEL=os.environ.get("MODEL", "artifacts/tiny-llama"),
                   ADAPTER_DIR=os.environ.get("ADAPTER_DIR", "artifacts/adapters"),
                   LORA_TARGETS="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj", LORA_SLOTS="2")
        log = open(os.path.join(ROOT, "logs", f"auto-worker-{idx}.log"), "w")
        self.proc = subprocess.Popen([sys.executable, "-m", "loramesh.worker"], cwd=ROOT, env=env,
                                     stdout=log, stderr=subprocess.STDOUT)

    def inflight(self):
        try:
            s = http(self.url + "/state", timeout=1)
            return s.get("queue_depth", 0) + s.get("running", 0)
        except Exception:  # noqa: BLE001 — still starting
            return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:8080")
    ap.add_argument("--min", type=int, default=1)
    ap.add_argument("--max", type=int, default=3)
    ap.add_argument("--target", type=float, default=4, help="in-flight requests per replica")
    ap.add_argument("--interval", type=float, default=3)
    ap.add_argument("--down-window", type=float, default=20)
    ap.add_argument("--run-for", type=float, default=0, help="stop after N seconds (0 = forever)")
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    pods, next_idx, recs, t0 = [], 1, [], time.time()

    def add():
        nonlocal next_idx
        p = Pod(next_idx, 8100 + next_idx); next_idx += 1
        pods.append(p)
        http(a.gateway + "/gateway/workers", "POST", {"url": p.url})   # gateway polls; routes once /state says ready

    def remove():
        p = pods.pop()                                                   # newest first
        try:
            http(p.url + "/admin/drain", "POST")                         # preStop
            while http(p.url + "/admin/drain")["inflight"]:
                time.sleep(0.5)
        except Exception:  # noqa: BLE001
            pass
        http(a.gateway + f"/gateway/workers?url={p.url}", "DELETE")
        p.proc.terminate(); p.proc.wait(10)                              # SIGTERM

    for _ in range(a.min):
        add()
    print(f"{'t':>5} {'inflight':>8} {'raw':>4} {'desired':>7} {'replicas':>8}", flush=True)
    try:
        while not a.run_for or time.time() - t0 < a.run_for:
            metric = sum(p.inflight() for p in pods)
            raw = min(a.max, max(a.min, math.ceil(metric / a.target)))
            now = time.time()
            recs = [(t, r) for t, r in recs if now - t <= a.down_window] + [(now, raw)]
            desired = raw if raw >= len(pods) else max(r for _, r in recs)   # scale-down stabilization
            print(f"{now - t0:5.0f} {metric:8d} {raw:4d} {desired:7d} {len(pods):8d}", flush=True)
            while len(pods) < desired:
                add(); print(f"      + scale up   -> {len(pods)} replicas", flush=True)
            while len(pods) > desired:
                remove(); print(f"      - scale down -> {len(pods)} replicas (drained)", flush=True)
            time.sleep(a.interval)
    finally:
        for p in pods:
            p.proc.terminate()


if __name__ == "__main__":
    main()
