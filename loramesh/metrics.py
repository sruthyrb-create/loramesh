"""
Prometheus metrics. Prometheus scrapes /metrics; KEDA queries Prometheus to autoscale.
Guide: docs/04-worker-api.md, docs/06-kubernetes-autoscaling.md
"""
from prometheus_client import Counter, Gauge, Histogram

# Buckets tuned for LLM latencies (seconds).
_LAT = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)
_ITL = (0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64)

QUEUE_DEPTH = Gauge("loramesh_queue_depth", "Requests waiting for admission (not yet prefilled)")
RUNNING = Gauge("loramesh_running_requests", "Requests currently decoding")
KV_SLOTS_FREE = Gauge("loramesh_kv_slots_free", "Free KV-cache slots")
DRAINING = Gauge("loramesh_draining", "1 while the pod is draining")
TTFT = Histogram("loramesh_ttft_seconds", "Time to first token (arrival -> first token)", ["adapter"], buckets=_LAT)
ITL = Histogram("loramesh_inter_token_latency_seconds", "Time between consecutive tokens", buckets=_ITL)
E2E = Histogram("loramesh_request_seconds", "End-to-end request latency", ["adapter"], buckets=_LAT)
BATCH = Histogram("loramesh_decode_batch_size", "Rows per decode step", buckets=(1, 2, 4, 8, 16, 32, 64))
GEN_TOKENS = Counter("loramesh_generated_tokens_total", "Generated tokens", ["adapter"])
PROMPT_TOKENS = Counter("loramesh_prompt_tokens_total", "Prompt tokens prefilled", ["adapter"])
REQUESTS = Counter("loramesh_requests_total", "Finished requests", ["adapter", "status"])
ADAPTER_LOADS = Counter("loramesh_adapter_loads_total", "Adapter loads into GPU slots", ["source"])
ADAPTER_EVICTIONS = Counter("loramesh_adapter_evictions_total", "Adapters evicted from GPU slots")
ADAPTER_LOAD_SECONDS = Histogram("loramesh_adapter_load_seconds", "Time to load an adapter into a slot", buckets=_ITL + (1.0, 2.0))
RESIDENT_ADAPTERS = Gauge("loramesh_resident_adapters", "Adapters resident in GPU slots")
OOM_EVENTS = Counter("loramesh_oom_events_total", "CUDA OOM events recovered from")
GPU_MEM = Gauge("loramesh_gpu_memory_bytes", "torch CUDA memory", ["kind"])
