"""Async repository for documents / chunks / entities / jobs."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import bindparam, delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    Chunk,
    Document,
    DocumentStatus,
    ExtractedEntity,
    JobStatus,
    ProcessingJob,
    Regulation,
)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class DocumentRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    # ---------------------------------------------------------- documents
    async def create_document(self, **kwargs) -> Document:
        doc = Document(**kwargs)
        self.session.add(doc)
        await self.session.flush()
        return doc

    async def get_document(self, document_id: uuid.UUID) -> Document | None:
        return await self.session.get(Document, document_id)

    async def get_by_checksum(self, checksum: str) -> Document | None:
        res = await self.session.execute(
            select(Document).where(
                Document.checksum_sha256 == checksum, Document.deleted_at.is_(None)
            )
        )
        return res.scalar_one_or_none()

    async def get_prior_version(
        self, filename: str, exclude_id: uuid.UUID, checksum: str
    ) -> Document | None:
        """Find an earlier completed document with the same filename but a
        DIFFERENT checksum — i.e. a prior version of the same logical RBI
        circular that this ingestion supersedes (temporal versioning, §9).
        Returns the most recently created such document, if any."""
        res = await self.session.execute(
            select(Document)
            .where(
                Document.original_filename == filename,
                Document.id != exclude_id,
                Document.checksum_sha256 != checksum,
                Document.deleted_at.is_(None),
            )
            .order_by(Document.created_at.desc())
            .limit(1)
        )
        return res.scalar_one_or_none()

    async def list_documents(
        self, page: int = 1, page_size: int = 20, status: str | None = None
    ) -> tuple[list[Document], int]:
        q = select(Document).where(Document.deleted_at.is_(None))
        if status:
            q = q.where(Document.status == status)
        total = (await self.session.execute(
            select(func.count()).select_from(q.subquery())
        )).scalar_one()
        rows = (await self.session.execute(
            q.order_by(Document.created_at.desc())
             .offset((page - 1) * page_size).limit(page_size)
        )).scalars().all()
        return list(rows), total

    async def set_status(self, document_id: uuid.UUID, status: DocumentStatus, **extra) -> None:
        await self.session.execute(
            update(Document).where(Document.id == document_id)
            .values(status=status.value, **extra)
        )

    # ------------------------------------------------------------- chunks
    async def replace_chunks(self, document_id: uuid.UUID, chunks: list[Chunk]) -> None:
        """DELETE old → INSERT new (re-ingestion safe). Retained for callers
        that persist a flat chunk list; the parent-child pipeline uses
        delete_chunks + a two-phase insert in DocumentService instead."""
        await self.delete_chunks(document_id)
        self.session.add_all(chunks)
        await self.session.flush()

    async def delete_chunks(self, document_id: uuid.UUID) -> None:
        """Re-ingestion safe deletion. Children are removed before parents to
        avoid tripping the self-referential parent_id FK."""
        await self.session.execute(
            delete(Chunk).where(
                Chunk.document_id == document_id, Chunk.chunk_role == "child"
            )
        )
        await self.session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        await self.session.flush()

    async def get_chunks(self, document_id: uuid.UUID) -> list[Chunk]:
        res = await self.session.execute(
            select(Chunk)
            .where(Chunk.document_id == document_id)
            .order_by(Chunk.chunk_role, Chunk.chunk_index)
        )
        return list(res.scalars().all())

    async def keyword_search(self, query: str, limit: int = 30) -> list[dict]:
        """BM25-ish full text search via websearch_to_tsquery + ts_rank, over
        CHILD chunks only (parents are a context unit, not a search target).
        Returns parent_hierarchical_id so the retriever can expand a hit to its
        parent and merge with the vector/graph legs on the same key."""
        from sqlalchemy import text as sql_text

        res = await self.session.execute(sql_text("""
            SELECT c.id::text AS chunk_id, c.document_id::text AS document_id,
                   c.hierarchical_id AS hierarchical_id,
                   c.parent_hierarchical_id AS parent_hierarchical_id,
                   c.text, c.section_title, c.page_numbers, c.regulations_mentioned,
                   d.filename AS document_filename,
                   ts_rank(to_tsvector('english', c.text), websearch_to_tsquery('english', :q)) AS rank
            FROM chunks c
            JOIN documents d ON d.id = c.document_id AND d.deleted_at IS NULL
            WHERE c.chunk_role = 'child'
              AND to_tsvector('english', c.text) @@ websearch_to_tsquery('english', :q)
            ORDER BY rank DESC
            LIMIT :lim
        """), {"q": query, "lim": limit})
        return [dict(r._mapping) for r in res]

    async def get_parents_by_hier_ids(self, hier_ids: list[str]) -> list[dict]:
        """Fetch parent chunk text + metadata for a set of parent hierarchical
        ids (the retriever's merge keys), joined to documents for the filename.
        Used to expand child/graph hits into the parent section returned to the
        caller and fed to the LLM (small-to-big)."""
        if not hier_ids:
            return []
        from sqlalchemy import text as sql_text

        stmt = sql_text("""
            SELECT c.hierarchical_id, c.document_id::text AS document_id, c.text,
                   c.section_title, c.page_numbers, c.regulations_mentioned,
                   d.filename AS document_filename
            FROM chunks c
            JOIN documents d ON d.id = c.document_id AND d.deleted_at IS NULL
            WHERE c.chunk_role = 'parent' AND c.hierarchical_id IN :ids
        """).bindparams(bindparam("ids", expanding=True))
        res = await self.session.execute(stmt, {"ids": hier_ids})
        return [dict(r._mapping) for r in res]

    # ------------------------------------------------------------ entities
    async def replace_entities(self, document_id: uuid.UUID, entities: list[ExtractedEntity]) -> None:
        await self.session.execute(
            delete(ExtractedEntity).where(ExtractedEntity.document_id == document_id)
        )
        self.session.add_all(entities)
        await self.session.flush()

    # ---------------------------------------------------------------- jobs
    async def create_job(self, document_id: uuid.UUID, job_type: str) -> ProcessingJob:
        job = ProcessingJob(document_id=document_id, job_type=job_type)
        self.session.add(job)
        await self.session.flush()
        return job

    async def update_job(self, job_id: uuid.UUID, **values) -> None:
        await self.session.execute(
            update(ProcessingJob).where(ProcessingJob.id == job_id).values(**values)
        )

    async def mark_job_running(self, job_id: uuid.UUID, celery_task_id: str | None = None) -> None:
        values = {"status": JobStatus.RUNNING.value, "started_at": _now()}
        if celery_task_id:
            values["celery_task_id"] = celery_task_id
        await self.update_job(job_id, **values)

    async def mark_job_done(self, job_id: uuid.UUID, error: str | None = None) -> None:
        await self.update_job(
            job_id,
            status=JobStatus.FAILED.value if error else JobStatus.COMPLETED.value,
            error_message=(error or "")[:2000] or None,
            completed_at=_now(),
        )

    # ------------------------------------------------------- regulations
    async def get_regulations(self, codes: list[str] | None = None) -> list[Regulation]:
        q = select(Regulation)
        if codes:
            q = q.where(Regulation.code.in_(codes))
        return list((await self.session.execute(q)).scalars().all())

    async def upsert_regulation(self, code: str, **kwargs) -> Regulation:
        existing = (await self.session.execute(
            select(Regulation).where(Regulation.code == code)
        )).scalar_one_or_none()
        if existing:
            for k, v in kwargs.items():
                if v is not None:
                    setattr(existing, k, v)
            return existing
        reg = Regulation(code=code, **kwargs)
        self.session.add(reg)
        await self.session.flush()
        return reg