"""Pydantic v2 schemas (API contracts)."""
from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


# ----------------------------------------------------------------- Auth
class LoginRequest(BaseModel):
    username: str
    password: str


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshRequest(BaseModel):
    refresh_token: str


# ------------------------------------------------------------- Documents
class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    status: str
    doc_type: str | None = None
    title: str | None = None
    page_count: int | None = None
    word_count: int | None = None
    regulations_detected: list[str] | None = None
    extraction_completed_at: datetime | None = None
    indexing_completed_at: datetime | None = None
    created_at: datetime


class DocumentList(BaseModel):
    items: list[DocumentOut]
    total: int
    page: int
    page_size: int


class ReprocessResponse(BaseModel):
    document_id: uuid.UUID
    job_id: uuid.UUID
    celery_task_id: str
    status: str = "queued"


# ---------------------------------------------------------------- Query
class QueryRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=10, ge=1, le=50)
    regulation_codes: list[str] | None = None
    use_graph: bool = True
    use_keyword: bool = True


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    document_filename: str | None = None
    section_title: str | None = None
    page_numbers: list[int] | None = None
    regulation_codes: list[str] | None = None
    text: str
    score: float
    sources: list[str]  # which retrieval legs surfaced it: vector/keyword/graph


class RelatedObligation(BaseModel):
    text: str
    confidence: float | None = None


class GraphContext(BaseModel):
    regulation_code: str
    regulation_title: str | None = None
    related_obligations: list[RelatedObligation] = []


class QueryResponse(BaseModel):
    query: str
    chunks: list[RetrievedChunk]
    graph_context: list[GraphContext] = []
    latency_ms: float


class AnswerRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=8, ge=1, le=50)
    regulation_codes: list[str] | None = None
    use_graph: bool = True
    use_keyword: bool = True


class AnswerResponse(BaseModel):
    query: str
    answer: str
    answer_status: str                 # ok | unavailable | no_context
    answer_error: str | None = None
    model: str
    chunks: list[RetrievedChunk]        # the cited sources ([1], [2], … in order)
    graph_context: list[GraphContext] = []
    latency_ms: float


class CompareRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    regulation_codes: list[str] = Field(min_length=2, max_length=5)  # 2-5 regs to compare
    limit: int = Field(default=6, ge=1, le=20)  # chunks retrieved PER regulation


class ComparisonGroup(BaseModel):
    regulation_code: str
    chunks: list[RetrievedChunk]


class CompareResponse(BaseModel):
    query: str
    answer: str                         # the synthesized comparison (with [code:n] citations)
    answer_status: str
    answer_error: str | None = None
    model: str
    groups: list[ComparisonGroup]       # the per-regulation source chunks
    latency_ms: float


# ----------------------------------------------------------- Compliance
class GapReportRequest(BaseModel):
    regulation_ids: list[str]
    doc_ids: list[uuid.UUID] = []


class ObligationFinding(BaseModel):
    obligation_id: str
    regulation_code: str
    obligation_text: str
    severity: str
    status: str  # implemented | gap | partial
    confidence: float
    evidence_chunk_ids: list[str] = []
    gap_narrative: str | None = None


class GapReport(BaseModel):
    regulation_codes: list[str]
    generated_at: datetime
    total_obligations: int
    implemented: int
    gaps: int
    partial: int
    findings: list[ObligationFinding]


# ---------------------------------------------------------------- Misc
class HealthResponse(BaseModel):
    status: str
    services: dict[str, str]