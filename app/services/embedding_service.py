"""bge-m3 embedding service. 1024-dim dense vectors, 8192-token context.
Loads once per process onto the configured device (cuda in worker, cpu in API).
All vectors L2-normalized so Qdrant cosine ≈ dot. bge-m3 needs NO query prefix.
"""
from __future__ import annotations

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)


class EmbeddingService:
    _model = None
    _device: str | None = None

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            device = settings.embedding_device
            model_kwargs = {}
            if device == "cuda":
                try:
                    if not torch.cuda.is_available():
                        log.warning("embeddings.cuda_unavailable_falling_back_cpu",
                                    hint="check torch cu128 build + NVIDIA container runtime")
                        device = "cpu"
                    else:
                        log.info("embeddings.gpu", name=torch.cuda.get_device_name(0))
                        # fp16 roughly halves both resident weight memory and
                        # per-batch activation memory on an 8GB card that also
                        # has to hold the reranker model in the same process —
                        # this is the single biggest lever against CUDA OOM here.
                        model_kwargs["torch_dtype"] = torch.float16
                except ImportError:
                    device = "cpu"
            cls._model = SentenceTransformer(
                settings.embedding_model, device=device, model_kwargs=model_kwargs or None
            )
            # Bound the worst case: an oversized table child (chunker keeps
            # tables atomic, never splitting even past child_max_tokens) can
            # otherwise demand full 8192-token attention memory and, batched
            # alongside 15 other texts, spike VRAM past what's left after the
            # resident models. 2048 tokens comfortably covers every normal
            # ~250-380 token child and still fits large tables without the
            # worst-case blowup.
            try:
                cls._model.max_seq_length = min(cls._model.max_seq_length or 8192, 2048)
            except Exception:  # noqa: BLE001
                pass
            cls._device = device
            log.info("embeddings.model_loaded", model=settings.embedding_model, device=device,
                     dtype=str(model_kwargs.get("torch_dtype")), max_seq_length=cls._model.max_seq_length)
        return cls._model

    def embed_texts(self, texts: list[str], normalize: bool = True) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        settings = get_settings()
        batch_size = settings.embedding_batch_size
        try:
            vecs = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:  # noqa: BLE001
            # CUDA OOM on this batch (e.g. several oversized table chunks
            # landed together after length-sorting) — free the cache and
            # retry once with a much smaller batch instead of failing the
            # whole document/task.
            if "out of memory" not in str(exc).lower():
                raise
            log.warning("embeddings.cuda_oom_retry_smaller_batch",
                        original_batch_size=batch_size, texts=len(texts))
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            vecs = model.encode(
                texts,
                batch_size=1,
                normalize_embeddings=normalize,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        return [v.tolist() for v in vecs]

    def embed_query(self, query: str) -> list[float]:
        prefix = get_settings().embedding_query_prefix
        return self.embed_texts([f"{prefix}{query}" if prefix else query])[0]