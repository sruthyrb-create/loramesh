"""
preStop hook: ask the worker to drain, then block until in-flight generations finish.

Kubernetes runs this BEFORE sending SIGTERM, and the whole thing must finish inside
terminationGracePeriodSeconds. Uses only the stdlib so it works in any image.

    python -m loramesh.drain --port 8000 --timeout 150
Guide: docs/06-kubernetes-autoscaling.md (section "Graceful drain")
"""
import argparse
import json
import sys
import time
import urllib.request


def call(url, method="GET"):
    req = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--timeout", type=float, default=150)
    ap.add_argument("--settle", type=float, default=3, help="extra wait so the gateway sees draining=true")
    a = ap.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    try:
        print("drain:", call(base + "/admin/drain", "POST"), flush=True)
    except Exception as e:  # noqa: BLE001
        print("drain request failed:", e, flush=True); return 0
    time.sleep(a.settle)
    deadline = time.time() + a.timeout
    while time.time() < deadline:
        try:
            n = call(base + "/admin/drain")["inflight"]
        except Exception:  # noqa: BLE001
            return 0
        if n == 0:
            print("drained", flush=True); return 0
        time.sleep(1)
    print("drain timeout; remaining requests will be cut", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
