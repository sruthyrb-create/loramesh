"""
Adapter registry: a 3-tier cache, like CPU caches but for LoRA weights.

    disk (all adapters, PEFT dirs)  ->  host RAM (LRU, decoded tensors)  ->  GPU slots (LRU, few)

GPU slots are reference-counted: a slot used by any running request is pinned and
can't be evicted. Only the engine thread calls acquire/release, so no lock is needed
for slot state; the host cache has a lock because the API thread can prefetch into it.

Guide: docs/03-engine-kv-cache-and-batching.md
"""
from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Optional

from . import metrics as M
from .lora import LoRAWeights, load_peft_adapter, lora_modules

log = logging.getLogger("loramesh.adapters")


class AdapterError(Exception):
    pass


class AdapterRegistry:
    def __init__(self, model, adapter_dir: str, num_slots: int, host_cache_size: int = 32):
        self.model = model
        self.adapter_dir = adapter_dir
        self.num_slots = num_slots
        self.modules = lora_modules(model)
        self.max_rank = model.lora_max_rank
        self.targets = set(model.lora_targets)
        self.slot_of: "OrderedDict[str, int]" = OrderedDict()   # resident adapters, LRU order
        self.refcount = {s: 0 for s in range(1, num_slots + 1)}
        self.free = list(range(num_slots, 0, -1))
        self.host: "OrderedDict[str, LoRAWeights]" = OrderedDict()
        self.host_cache_size = host_cache_size
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- discovery
    def available(self) -> list:
        if not os.path.isdir(self.adapter_dir):
            return []
        return sorted(d for d in os.listdir(self.adapter_dir)
                      if os.path.exists(os.path.join(self.adapter_dir, d, "adapter_config.json")))

    def exists(self, name: str) -> bool:
        return os.path.exists(os.path.join(self.adapter_dir, name, "adapter_config.json"))

    def resident(self) -> list:
        return list(self.slot_of)

    # ---------------------------------------------------------------- host tier
    def fetch_host(self, name: str) -> LoRAWeights:
        with self._lock:
            if name in self.host:
                self.host.move_to_end(name)
                return self.host[name]
        if not self.exists(name):
            raise AdapterError(f"unknown adapter {name!r}")
        w = load_peft_adapter(os.path.join(self.adapter_dir, name), name)
        if w.rank > self.max_rank:
            raise AdapterError(f"adapter {name} rank {w.rank} > max rank {self.max_rank}")
        extra = set(w.targets) - self.targets
        if extra:
            raise AdapterError(f"adapter {name} targets {sorted(extra)} not injected (LORA_TARGETS)")
        # Convert to the serving dtype ONCE here (not on every GPU load). On CUDA also pin the host copy:
        # page-locked memory lets the GPU pull it by DMA, typically ~2x faster than pageable memory.
        mod0 = next(iter(self.modules.values()))
        pin = mod0.lora_A.is_cuda
        conv = lambda t: t.to(mod0.lora_A.dtype).contiguous()
        w.tensors = {k: ((conv(A).pin_memory(), conv(B).pin_memory()) if pin else (conv(A), conv(B)))
                     for k, (A, B) in w.tensors.items()}
        with self._lock:
            self.host[name] = w
            while len(self.host) > self.host_cache_size:
                self.host.popitem(last=False)
        return w

    # ---------------------------------------------------------------- GPU tier
    def acquire(self, name: str) -> Optional[int]:
        """Return a GPU slot holding `name` (loading/evicting as needed) or None if all slots are pinned."""
        if name in self.slot_of:
            slot = self.slot_of[name]
            self.slot_of.move_to_end(name)
            self.refcount[slot] += 1
            return slot
        slot = self._free_slot()
        if slot is None:
            return None
        t0 = time.perf_counter()
        source = "host" if name in self.host else "disk"
        w = self.fetch_host(name)
        for key, mod in self.modules.items():
            if key in w.tensors:
                A, B = w.tensors[key]
                mod.write_slot(slot, A, B, w.scale)
            else:
                mod.write_slot(slot, None, None, 0.0)   # adapter doesn't touch this projection
        self.slot_of[name] = slot
        self.refcount[slot] = 1
        M.ADAPTER_LOADS.labels(source).inc()
        M.ADAPTER_LOAD_SECONDS.observe(time.perf_counter() - t0)
        M.RESIDENT_ADAPTERS.set(len(self.slot_of))
        log.info("loaded adapter %s into slot %d from %s (%.1f ms)", name, slot, source, 1e3 * (time.perf_counter() - t0))
        return slot

    def release(self, name: str):
        slot = self.slot_of.get(name)
        if slot is not None and self.refcount[slot] > 0:
            self.refcount[slot] -= 1

    def _free_slot(self) -> Optional[int]:
        if self.free:
            return self.free.pop()
        for victim, slot in self.slot_of.items():      # iterate oldest -> newest (LRU)
            if self.refcount[slot] == 0:
                del self.slot_of[victim]
                M.ADAPTER_EVICTIONS.inc()
                log.info("evicted adapter %s from slot %d", victim, slot)
                return slot
        return None

    def can_acquire(self, name: str) -> bool:
        return name in self.slot_of or bool(self.free) or any(self.refcount[s] == 0 for s in self.slot_of.values())
