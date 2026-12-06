"""SQLAlchemy 2.0 declarative models — mirrors the schema in the design doc."""
from __future__ import annotations

import enum
import uuid
from datetime import datetime

from sqlalchemy import (
    ARRAY,
    BigInteger,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class DocumentStatus(str, enum.Enum):
    PENDING = "pending"
    EXTRACTING = "extracting"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING_GRAPH = "indexing_graph"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def _uuid() -> uuid.UUID:
    return uuid.uuid4()


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.now(), onupdate=func.now()
    )


class Document(Base, TimestampMixin):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    filename: Mapped[str] = mapped_column(String(512))
    original_filename: Mapped[str | None] = mapped_column(String(512))
    file_path: Mapped[str] = mapped_column(String(1024))
    file_size_bytes: Mapped[int | None] = mapped_column(BigInteger)
    checksum_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(32), default=DocumentStatus.PENDING.value)
    doc_type: Mapped[str | None] = mapped_column(String(32))  # pdf_native | pdf_scanned
    title: Mapped[str | None] = mapped_column(String(1024))
    author: Mapped[str | None] = mapped_column(String(512))
    page_count: Mapped[int | None] = mapped_column(Integer)
    word_count: Mapped[int | None] = mapped_column(Integer)
    language: Mapped[str | None] = mapped_column(String(8), default="en")
    regulations_detected: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    tags: Mapped[dict | None] = mapped_column(JSONB, default=dict)
    extraction_started_at: Mapped[datetime | None]
    extraction_completed_at: Mapped[datetime | None]
    indexing_completed_at: Mapped[datetime | None]
    deleted_at: Mapped[datetime | None]

    chunks: Mapped[list[Chunk]] = relationship(back_populates="document", cascade="all, delete-orphan")
    entities: Mapped[list[ExtractedEntity]] = relationship(back_populates="document", cascade="all, delete-orphan")
    jobs: Mapped[list[ProcessingJob]] = relationship(back_populates="document", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_documents_status_deleted", "status", "deleted_at"),
        Index("ix_documents_created_desc", text("created_at DESC")),
    )


class Chunk(Base, TimestampMixin):
    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    qdrant_point_id: Mapped[str | None] = mapped_column(String(64), index=True)
    neo4j_node_id: Mapped[str | None] = mapped_column(String(64))
    text: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int] = mapped_column(Integer)
    hierarchical_id: Mapped[str | None] = mapped_column(String(128))

    # --- parent-child ('small-to-big') chunking ---
    # role: 'parent' = heading-bounded section, stored as LLM context, NOT embedded.
    #       'child'  = sentence window inside a parent, embedded + keyword-indexed.
    chunk_role: Mapped[str] = mapped_column(String(8), default="child")
    # Self-FK: a child points to its parent chunk row. NULL on parent rows.
    parent_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("chunks.id", ondelete="CASCADE"), index=True
    )
    # Denormalized parent hierarchical id ("{document}::parent_K"), copied onto
    # children + their Qdrant payload so retrieval can expand a child hit to its
    # parent without a DB join, and the graph leg can merge on the same key.
    parent_hierarchical_id: Mapped[str | None] = mapped_column(String(128), index=True)

    page_numbers: Mapped[list[int] | None] = mapped_column(ARRAY(Integer))
    start_char: Mapped[int | None] = mapped_column(Integer)
    end_char: Mapped[int | None] = mapped_column(Integer)
    token_count: Mapped[int | None] = mapped_column(Integer)
    section_title: Mapped[str | None] = mapped_column(String(512))
    section_level: Mapped[int | None] = mapped_column(Integer)
    regulations_mentioned: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    chunk_metadata: Mapped[dict | None] = mapped_column(JSONB, default=dict)

    document: Mapped[Document] = relationship(back_populates="chunks")
    # Self-referential parent/children. No delete-orphan here on purpose — the
    # DB-level ondelete="CASCADE" on parent_id plus the Document.chunks cascade
    # handle cleanup, avoiding a double delete-orphan on the same rows.
    parent: Mapped[Chunk | None] = relationship(
        "Chunk", remote_side="Chunk.id", back_populates="children"
    )
    children: Mapped[list[Chunk]] = relationship(
        "Chunk", back_populates="parent"
    )

    __table_args__ = (
        Index("ix_chunks_regulations_gin", "regulations_mentioned", postgresql_using="gin"),
        Index("ix_chunks_parent_hier", "parent_hierarchical_id"),
        Index("ix_chunks_role", "chunk_role"),
    )


class ExtractedEntity(Base, TimestampMixin):
    __tablename__ = "extracted_entities"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("chunks.id", ondelete="SET NULL"))
    neo4j_node_id: Mapped[str | None] = mapped_column(String(64))
    surface_text: Mapped[str] = mapped_column(String(512))
    normalized_text: Mapped[str] = mapped_column(String(512), index=True)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    context_sentence: Mapped[str | None] = mapped_column(Text)
    entity_metadata: Mapped[dict | None] = mapped_column(JSONB, default=dict)

    document: Mapped[Document] = relationship(back_populates="entities")


class Regulation(Base, TimestampMixin):
    __tablename__ = "regulations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    code: Mapped[str] = mapped_column(String(64), unique=True)
    title: Mapped[str | None] = mapped_column(String(1024))
    description: Mapped[str | None] = mapped_column(Text)
    effective_date: Mapped[datetime | None]
    expiry_date: Mapped[datetime | None]
    category: Mapped[str | None] = mapped_column(String(128), index=True)
    rbi_url: Mapped[str | None] = mapped_column(String(1024))
    tags: Mapped[list[str] | None] = mapped_column(ARRAY(Text))


class ProcessingJob(Base, TimestampMixin):
    __tablename__ = "processing_jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    job_type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default=JobStatus.QUEUED.value, index=True)
    celery_task_id: Mapped[str | None] = mapped_column(String(64))
    error_message: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime | None]
    completed_at: Mapped[datetime | None]

    document: Mapped[Document] = relationship(back_populates="jobs")


class RBIDocumentIndex(Base, TimestampMixin):
    __tablename__ = "rbi_document_index"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=_uuid)
    source: Mapped[str] = mapped_column(String(64))  # master_directions | notifications | circulars
    rbi_url: Mapped[str] = mapped_column(String(1024), unique=True)
    document_title: Mapped[str | None] = mapped_column(String(1024))
    downloaded_at: Mapped[datetime | None]
    content_hash_sha256: Mapped[str | None] = mapped_column(String(64), unique=True)
    registered_document_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"))