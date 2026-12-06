"""Celery application + tasks.

THE event-loop fix lives in ``_run_async``:

    asyncpg connections hold references to the event loop that created them.
    Under Celery prefork, a loop reused or left dirty between tasks produced
    the infamous pair of errors:
        RuntimeError: Event loop is closed
        RuntimeError: ... Future attached to a different loop

    Cure: every task gets a *brand-new* loop, runs its coroutine, then
    **disposes the SQLAlchemy engine inside that same loop** before the loop
    is closed. Combined with NullPool (app.database), no connection can ever
    outlive — or cross — a loop boundary.
"""
from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any

import structlog
from celery import Celery
from celery.schedules import crontab

from app.config import get_settings

log = structlog.get_logger(__name__)

settings = get_settings()

celery_app = Celery(
    "kgrag",
    broker=settings.redis_celery_broker,
    backend=settings.redis_celery_backend,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="Asia/Kolkata",
    enable_utc=True,
    worker_prefetch_multiplier=1,        # GPU tasks are heavy — no hoarding
    task_acks_late=True,
    task_routes={
        "app.celery_app.ingest_document_task": {"queue": "ingestion"},
        "app.celery_app.compliance_report_task": {"queue": "analytics"},
        "app.celery_app.rbi_monitor_task": {"queue": "monitoring"},
        # Reranking runs on the GPU worker. Its own queue so interactive query
        # reranks are never stuck behind long-running ingestion jobs.
        "app.celery_app.rerank_task": {"queue": "reranking"},
    },
    beat_schedule={
        "rbi-notifications-every-30-min": {
            "task": "app.celery_app.rbi_monitor_task",
            "schedule": 30 * 60,
            "args": ("notifications",),
        },
        "rbi-circulars-hourly": {
            "task": "app.celery_app.rbi_monitor_task",
            "schedule": 60 * 60,
            "args": ("circulars",),
        },
        "rbi-master-directions-daily": {
            "task": "app.celery_app.rbi_monitor_task",
            "schedule": crontab(hour=2, minute=30),  # 02:30 IST, quiet hours
            "args": ("master_directions",),
        },
    },
)


def _run_async(coro: Coroutine) -> Any:
    """Run *coro* on a fresh event loop and clean up completely.

    Order matters:
      1. new_event_loop()        — never reuse a possibly-dirty loop
      2. run coroutine
      3. dispose_engine()        — INSIDE this loop, so asyncpg connections
                                   are closed by the loop that owns them
      4. shutdown async gens, close loop, detach
    """
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        try:
            from app.database import dispose_engine
            loop.run_until_complete(dispose_engine())          # ← the fix
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception as exc:  # never mask the task's own exception
            log.warning("celery.loop_cleanup_error", error=str(exc)[:200])
        finally:
            asyncio.set_event_loop(None)
            loop.close()


# ----------------------------------------------------------------- tasks
@celery_app.task(
    bind=True,
    name="app.celery_app.ingest_document_task",
    max_retries=3,
    default_retry_delay=120,            # exponential: 120s base, doubling
    autoretry_for=(Exception,),
    retry_backoff=120,
    retry_backoff_max=960,
    retry_jitter=True,
)
def ingest_document_task(self, document_id: str, job_id: str | None = None):
    """Full pipeline: extract → chunk → embed (GPU) → graph-index."""
    import uuid

    from app.services.document_service import DocumentService

    log.info("task.ingest_start", document_id=document_id, attempt=self.request.retries)
    service = DocumentService()
    _run_async(service.process_document(
        uuid.UUID(document_id),
        uuid.UUID(job_id) if job_id else None,
    ))
    log.info("task.ingest_done", document_id=document_id)
    return {"document_id": document_id, "status": "completed"}


@celery_app.task(name="app.celery_app.compliance_report_task")
def compliance_report_task(regulation_codes: list[str]):
    """Generate a gap report asynchronously (large categories)."""
    from app.database import get_session_factory
    from app.services.compliance_service import ComplianceService

    async def _run():
        factory = get_session_factory()
        async with factory() as session:
            report = await ComplianceService().gap_report(session, regulation_codes)
            return report.model_dump(mode="json")

    return _run_async(_run())


@celery_app.task(
    name="app.celery_app.rbi_monitor_task",
    autoretry_for=(Exception,),
    max_retries=3,
    retry_backoff=60,
    retry_backoff_max=600,
)
def rbi_monitor_task(source: str):
    """Scheduled by Beat: notifications/30min, circulars/60min, MDs/daily."""
    from app.monitoring.monitor_service import MonitorService

    log.info("task.monitor_start", source=source)
    return _run_async(MonitorService().run_cycle(source))


@celery_app.task(name="app.celery_app.rebuild_communities_task")
def rebuild_communities_task(min_edge_count: int = 1, min_community_size: int = 2):
    """Rebuild the Topic Community layer (Entities --belongs_to--> Topic
    Communities) over the entity co-occurrence graph. Global computation —
    run after an ingestion batch, not per-document. Synchronous (networkx +
    Neo4j sync driver), so no event loop needed.
    """
    from app.services.community_service import detect_communities

    log.info("task.rebuild_communities_start",
             min_edge_count=min_edge_count, min_community_size=min_community_size)
    summary = detect_communities(
        min_edge_count=min_edge_count, min_community_size=min_community_size
    )
    log.info("task.rebuild_communities_done", **summary)
    return summary


# --- GPU reranking -------------------------------------------------------
# The cross-encoder reranker (bge-reranker-large) is far too slow on CPU
# (~3-4s/candidate). It runs here on the worker's GPU instead. The backend
# dispatches rerank_task and waits for the scores. The model is cached at
# module level so it loads once per worker process, not per task.
_rerank_model = None


def _get_rerank_model():
    global _rerank_model
    if _rerank_model is None:
        import torch
        from sentence_transformers import CrossEncoder

        s = get_settings()
        automodel_args = {}
        if s.embedding_device == "cuda" and torch.cuda.is_available():
            # Same reasoning as embedding_service.py: this worker process
            # holds bge-m3 AND bge-reranker-large resident simultaneously on
            # one 8GB card. fp16 materially cuts both.
            automodel_args["torch_dtype"] = torch.float16
        _rerank_model = CrossEncoder(
            s.reranker_model,
            device=s.embedding_device,   # "cuda" on the worker
            max_length=512,
            tokenizer_args={"use_fast": True},
            automodel_args=automodel_args or None,
        )
        log.info("rerank_task.model_loaded", model=s.reranker_model,
                 device=s.embedding_device, dtype=str(automodel_args.get("torch_dtype")))
    return _rerank_model


@celery_app.task(name="app.celery_app.rerank_task")
def rerank_task(query: str, texts: list[str]) -> list[float]:
    """Score (query, text) pairs with the GPU cross-encoder. Returns a list of
    float scores aligned with `texts`. Pure compute — no DB, no event loop."""
    if not texts:
        return []
    model = _get_rerank_model()
    pairs = [[query, (t or "")[:2000]] for t in texts]
    try:
        scores = model.predict(pairs)
    except Exception as exc:  # noqa: BLE001
        if "out of memory" not in str(exc).lower():
            raise
        log.warning("rerank_task.cuda_oom_retry", texts=len(texts))
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        scores = model.predict(pairs, batch_size=1)
    # numpy floats -> json-serialisable python floats
    return [float(s) for s in scores]