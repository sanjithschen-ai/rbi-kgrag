"""Custom Prometheus metrics for kgrag.

The default prometheus-fastapi-instrumentator wiring in main.py only gives
you generic HTTP request count/latency/status — it can't tell you *why* a
query was slow or degraded. This module adds the metrics that actually map
to the failure modes we've hit and fixed: GPU rerank falling back to CPU,
CUDA OOM retries, which retrieval legs are contributing hits, and whether
LLM synthesis was available.

Import the counters/histograms you need directly, e.g.:
    from app.metrics import RERANK_FALLBACK, CUDA_OOM_RETRY
    RERANK_FALLBACK.inc()

Nothing here needs a running Prometheus server to work — prometheus_client
just accumulates in-process; /metrics (already exposed by
prometheus-fastapi-instrumentator in main.py) picks up any registered
collector automatically, including these, as long as this module has been
imported at least once before /metrics is scraped (importing it anywhere in
main.py's import chain is enough).
"""
from __future__ import annotations

from prometheus_client import Counter, Histogram

# --- Reranking -----------------------------------------------------------
RERANK_FALLBACK = Counter(
    "kgrag_rerank_worker_fallback_total",
    "Times the GPU worker rerank call failed/timed out and the backend fell "
    "back to a local (CPU) rerank. Should be ~0 in steady state; a nonzero "
    "rate means the worker isn't consuming the reranking queue, is OOMing, "
    "or is slower than rerank_worker_timeout.",
)

RERANK_LATENCY = Histogram(
    "kgrag_rerank_seconds",
    "End-to-end rerank call latency as seen by the backend, labeled by path.",
    labelnames=("path",),  # "worker" | "local_fallback"
    buckets=(0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 180),
)

# --- GPU memory pressure ---------------------------------------------------
CUDA_OOM_RETRY = Counter(
    "kgrag_cuda_oom_retry_total",
    "Times a CUDA OutOfMemoryError was caught and retried at a smaller "
    "batch size. Any nonzero rate means you're at/over the 8GB VRAM budget "
    "and should look at batch size, fp16, or what else is resident on the "
    "GPU (see embedding_service.py / celery_app.py rerank_task).",
    labelnames=("component",),  # "embedding" | "reranker"
)

# --- Retrieval quality / leg mix -----------------------------------------
RETRIEVAL_LEG_HITS = Counter(
    "kgrag_retrieval_leg_hits_total",
    "Candidates contributed per retrieval leg per query. If 'graph' stays "
    "at 0 across real queries, entity extraction/resolution is silently "
    "failing even though vector+keyword retrieval look fine.",
    labelnames=("leg",),  # "vector" | "keyword" | "graph"
)

RETRIEVAL_LATENCY = Histogram(
    "kgrag_retrieval_seconds",
    "Time spent in the hybrid retrieval stage (vector+keyword+graph merge, "
    "pre-rerank), per query.",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)

# --- LLM synthesis ---------------------------------------------------------
ANSWER_STATUS = Counter(
    "kgrag_answer_status_total",
    "Outcome of /queries/answer and /queries/compare LLM synthesis calls.",
    labelnames=("status",),  # "ok" | "unavailable" | "error"
)

ANSWER_LATENCY = Histogram(
    "kgrag_answer_seconds",
    "End-to-end /queries/answer latency including retrieval+rerank+LLM.",
    buckets=(0.5, 1, 2, 5, 10, 20, 30, 60),
)
