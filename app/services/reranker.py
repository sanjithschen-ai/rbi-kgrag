"""Cross-encoder reranking (bge-reranker-large).

Two execution paths:
  * Worker/GPU (preferred): dispatch a Celery rerank_task to the GPU worker and
    wait for scores. ~2-3s/query vs ~38s on CPU. Enabled by rerank_use_worker.
  * Local/CPU (fallback): score in-process with sentence-transformers'
    CrossEncoder. Used if the worker path is disabled or fails.

Either way, any failure degrades to the incoming fusion order rather than
500-ing the query.

Why CrossEncoder and not FlagEmbedding.FlagReranker: FlagReranker calls
``tokenizer.prepare_for_model(...)``, which only exists on the fast tokenizer;
current transformers can hand bge-reranker-large the slow XLMRobertaTokenizer,
which lacks it. CrossEncoder uses the fast tokenizer and a stable .predict().
"""
from __future__ import annotations

import asyncio

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)


class Reranker:
    _model = None
    _failed = False

    @classmethod
    def _get_model(cls):
        if cls._model is None and not cls._failed:
            try:
                from sentence_transformers import CrossEncoder

                settings = get_settings()
                device = settings.reranker_fallback_device  # always "cpu" — see config.py
                cls._model = CrossEncoder(
                    settings.reranker_model,
                    device=device,
                    max_length=512,
                    tokenizer_args={"use_fast": True},
                )
                log.info("reranker.loaded", model=settings.reranker_model, device=device)
            except Exception as exc:  # noqa: BLE001
                cls._failed = True
                log.warning("reranker.unavailable_passthrough", error=str(exc)[:200])
        return cls._model

    # -- worker (GPU) path -------------------------------------------------
    def _rerank_via_worker(self, query: str, texts: list[str]) -> list[float] | None:
        """Dispatch to the GPU worker and block for the result. Returns scores
        aligned with `texts`, or None on any failure (caller falls back)."""
        settings = get_settings()
        try:
            from app.celery_app import rerank_task

            async_result = rerank_task.delay(query, texts)
            scores = async_result.get(timeout=settings.rerank_worker_timeout)
            if isinstance(scores, list) and len(scores) == len(texts):
                return [float(s) for s in scores]
            log.warning("reranker.worker_bad_result", got=type(scores).__name__)
            return None
        except Exception as exc:  # noqa: BLE001
            log.warning("reranker.worker_failed_fallback", error=str(exc)[:200])
            return None

    # -- local (CPU) path --------------------------------------------------
    def _rerank_local(self, query: str, texts: list[str]) -> list[float] | None:
        model = self._get_model()
        if model is None:
            return None
        try:
            pairs = [[query, t] for t in texts]
            return [float(s) for s in model.predict(pairs)]
        except Exception as exc:  # noqa: BLE001
            log.warning("reranker.local_failed_passthrough", error=str(exc)[:200])
            return None

    def _apply(self, query: str, candidates: list, top_k: int) -> list:
        """Score candidates (worker first if enabled, else local) and return
        top_k. Degrades to fusion order if both paths fail."""
        if not candidates:
            return []
        settings = get_settings()
        texts = [(c.text or "")[:2000] for c in candidates]

        scores = None
        if getattr(settings, "rerank_use_worker", False):
            scores = self._rerank_via_worker(query, texts)
        if scores is None:
            scores = self._rerank_local(query, texts)

        if scores is None:
            # both paths unavailable — keep fusion order
            return sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]

        for c, s in zip(candidates, scores, strict=True):
            c.score = s
        return sorted(candidates, key=lambda c: c.score, reverse=True)[:top_k]

    def rerank(self, query: str, candidates: list, top_k: int) -> list:
        """Synchronous rerank (used by non-async callers / tests)."""
        return self._apply(query, candidates, top_k)

    async def rerank_async(self, query: str, candidates: list, top_k: int) -> list:
        """Async rerank — runs the (blocking) scoring in a thread so the worker
        wait or CPU compute never blocks the event loop."""
        return await asyncio.to_thread(self._apply, query, candidates, top_k)