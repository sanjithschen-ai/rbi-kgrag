"""Qdrant vector store wrapper.

``VectorPoint.build()`` is the single place payloads are constructed —
metadata field names are constants so the retriever, payload filters, and
graph backrefs never drift apart.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)

# Payload field constants — referenced by retriever filters too
F_CHUNK_ID = "chunk_id"
F_DOCUMENT_ID = "document_id"
F_DOCUMENT_FILENAME = "document_filename"
F_REGULATION_CODES = "regulation_codes"
F_PAGE_NUMBERS = "page_numbers"
F_SECTION_TITLE = "section_title"
F_CHUNK_TEXT = "chunk_text"
F_HIERARCHICAL_ID = "hierarchical_id"
F_PARENT_HIERARCHICAL_ID = "parent_hierarchical_id"   # NEW: child → parent link


@dataclass
class VectorPoint:
    point_id: str
    vector: list[float]
    payload: dict

    @classmethod
    def build(
        cls,
        *,
        vector: list[float],
        chunk_id: str,
        document_id: str,
        document_filename: str,
        chunk_text: str,
        regulation_codes: list[str] | None = None,
        page_numbers: list[int] | None = None,
        section_title: str | None = None,
        hierarchical_id: str | None = None,
        parent_hierarchical_id: str | None = None,   # NEW
    ) -> VectorPoint:
        return cls(
            point_id=str(uuid.uuid4()),
            vector=vector,
            payload={
                F_CHUNK_ID: chunk_id,
                F_DOCUMENT_ID: document_id,
                F_DOCUMENT_FILENAME: document_filename,
                F_REGULATION_CODES: regulation_codes or [],
                F_PAGE_NUMBERS: page_numbers or [],
                F_SECTION_TITLE: section_title or "",
                F_CHUNK_TEXT: chunk_text,
                F_HIERARCHICAL_ID: hierarchical_id or "",
                F_PARENT_HIERARCHICAL_ID: parent_hierarchical_id or "",
            },
        )


class VectorStore:
    _client = None

    @classmethod
    def _get_client(cls):
        if cls._client is None:
            from qdrant_client import QdrantClient

            cls._client = QdrantClient(url=get_settings().qdrant_url, timeout=30)
        return cls._client

    def ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams

        settings = get_settings()
        client = self._get_client()
        existing = {c.name for c in client.get_collections().collections}
        if settings.qdrant_collection_name not in existing:
            client.create_collection(
                collection_name=settings.qdrant_collection_name,
                vectors_config=VectorParams(
                    size=settings.qdrant_vector_size,
                    distance=Distance.COSINE,
                ),
            )
            log.info("qdrant.collection_created", name=settings.qdrant_collection_name)

    def upsert(self, points: list[VectorPoint]) -> None:
        from qdrant_client.models import PointStruct

        if not points:
            return
        self.ensure_collection()
        client = self._get_client()
        client.upsert(
            collection_name=get_settings().qdrant_collection_name,
            points=[
                PointStruct(id=p.point_id, vector=p.vector, payload=p.payload)
                for p in points
            ],
            wait=True,
        )
        log.info("qdrant.upserted", count=len(points))

    def delete_by_document(self, document_id: str) -> None:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        self.ensure_collection()
        self._get_client().delete(
            collection_name=get_settings().qdrant_collection_name,
            points_selector=FilterSelector(filter=Filter(must=[
                FieldCondition(key=F_DOCUMENT_ID, match=MatchValue(value=document_id))
            ])),
        )

    def search(
        self,
        vector: list[float],
        limit: int,
        regulation_codes: list[str] | None = None,
    ) -> list[dict]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        self.ensure_collection()
        flt = None
        if regulation_codes:
            flt = Filter(must=[FieldCondition(
                key=F_REGULATION_CODES, match=MatchAny(any=regulation_codes)
            )])
        hits = self._get_client().search(
            collection_name=get_settings().qdrant_collection_name,
            query_vector=vector,
            limit=limit,
            query_filter=flt,
            with_payload=True,
        )
        return [{"score": h.score, **(h.payload or {})} for h in hits]
