"""Stage 4 tests: routing policy properties.  pytest -q tests/test_router.py"""
import random
from collections import Counter

from loramesh.router import WorkerView, choose


def pods(n, **kw):
    return [WorkerView(f"http://p{i}", pod=f"p{i}", ready=True, **kw) for i in range(n)]


def test_affinity_is_stable_and_spread():
    ws = pods(4)
    owners = {f"adapter-{i}": choose(ws, f"adapter-{i}")[0][0].pod for i in range(400)}
    # same adapter -> same pod every time
    assert all(choose(ws, a)[0][0].pod == p for a, p in list(owners.items())[:50])
    # adapters spread roughly evenly (each pod gets 25% ± 7%)
    c = Counter(owners.values())
    assert all(72 <= v <= 128 for v in c.values()), c


def test_rendezvous_minimal_disruption():
    """Removing one pod only moves the adapters that lived on it (~1/n of them)."""
    ws = pods(4)
    before = {f"a{i}": choose(ws, f"a{i}")[0][0].pod for i in range(1000)}
    after = {a: choose(ws[:3], a)[0][0].pod for a in before}
    moved = [a for a in before if before[a] != after[a]]
    assert all(before[a] == "p3" for a in moved)


def test_warm_pod_preferred():
    ws = pods(3)
    ws[2].resident = {"x"}
    order, reason = choose(ws, "x")
    assert order[0] is ws[2] and reason == "warm"


def test_bounded_load_spills_hot_adapter():
    ws = pods(3)
    home = choose(ws, "hot")[0][0]
    home.queue_depth = 20                       # hot adapter has piled up on its home pod
    first, reason = choose(ws, "hot")
    assert first[0] is not home and reason in ("affinity", "overflow")


def test_draining_and_unready_excluded():
    ws = pods(3)
    ws[0].draining, ws[1].ready = True, False
    order, _ = choose(ws, "anything")
    assert [w.pod for w in order] == ["p2"]
    for w in ws:
        w.ready = False
    assert choose(ws, "a") == ([], "none")


def test_p2c_for_base_avoids_busy_pod():
    ws = pods(4)
    ws[0].running = 50
    rng = random.Random(0)
    picks = Counter(choose(ws, None, rng=rng)[0][0].pod for _ in range(1000))
    assert picks["p0"] == 0     # p0 loses every pairwise comparison
