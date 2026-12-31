"""
Adapter-aware routing policy (pure functions, no I/O — easy to unit test).

Goal: send requests for adapter X to a pod where X is already resident in a GPU slot
(warm: no load cost, no eviction churn), without letting a popular adapter overload one pod.

    1. Candidates = pods that are ready and not draining.
    2. Base-model requests: "power of two choices" (pick 2 at random, take the less loaded).
    3. Adapter requests:
         cap = ceil((1 + eps) * (total_load + 1) / n)        # bounded-load consistent hashing
         a) warm pods (adapter resident) under the cap -> least loaded of them        reason="warm"
         b) else the highest rendezvous-hash pod under the cap                        reason="affinity"
         c) else the least loaded pod overall                                         reason="overflow"
    The remaining candidates (by load) follow, so the proxy can retry on failure.

Guide: docs/05-gateway-routing.md
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WorkerView:
    url: str
    pod: str = ""
    ready: bool = False
    draining: bool = False
    queue_depth: int = 0
    running: int = 0
    max_batch: int = 1
    resident: set = field(default_factory=set)
    local_inflight: int = 0          # requests THIS gateway has open to the pod right now
    failures: int = 0
    last_seen: float = 0.0

    @property
    def load(self) -> int:
        # The pod's report is up to one poll interval stale; our own open count is instant.
        return max(self.queue_depth + self.running, self.local_inflight)

    def as_dict(self):
        return {"url": self.url, "pod": self.pod, "ready": self.ready, "draining": self.draining,
                "load": self.load, "queue_depth": self.queue_depth, "running": self.running,
                "local_inflight": self.local_inflight, "resident": sorted(self.resident),
                "age_s": round(time.time() - self.last_seen, 2) if self.last_seen else None}


def hrw_score(key: str, node: str) -> int:
    """Rendezvous (highest-random-weight) hash: every (key,node) pair gets a pseudo-random score."""
    return int.from_bytes(hashlib.sha256(f"{key}|{node}".encode()).digest()[:8], "big")


def choose(workers: list, adapter: Optional[str], eps: float = 0.25, rng: Optional[random.Random] = None):
    """Return (ordered candidate list, reason)."""
    rng = rng or random
    cands = [w for w in workers if w.ready and not w.draining]
    if not cands:
        return [], "none"
    by_load = sorted(cands, key=lambda w: w.load)
    if not adapter:
        if len(cands) == 1:
            return cands, "single"
        a, b = rng.sample(cands, 2)
        best = a if a.load <= b.load else b
        return [best] + [w for w in by_load if w is not best], "p2c"

    cap = math.ceil((1 + eps) * (sum(w.load for w in cands) + 1) / len(cands))
    ranked = sorted(cands, key=lambda w: hrw_score(adapter, w.pod or w.url), reverse=True)
    warm = [w for w in ranked if adapter in w.resident and w.load < cap]
    if warm:
        best, reason = min(warm, key=lambda w: w.load), "warm"
    else:
        under = [w for w in ranked if w.load < cap]
        best, reason = (under[0], "affinity") if under else (by_load[0], "overflow")
    return [best] + [w for w in by_load if w is not best], reason
