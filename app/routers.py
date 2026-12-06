"""API routers: documents, queries, compliance, health."""
from __future__ import annotations

import uuid

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_current_user, require_roles
from app.database import get_db
from app.repositories.document_repository import DocumentRepository
from app.schemas import (
    AnswerRequest,
    AnswerResponse,
    CompareRequest,
    CompareResponse,
    DocumentList,
    DocumentOut,
    GapReport,
    GapReportRequest,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReprocessResponse,
)
from app.services.compliance_service import ComplianceService
from app.services.query_service import QueryService

log = structlog.get_logger(__name__)

router = APIRouter()
documents_router = APIRouter(prefix="/documents", tags=["documents"])
queries_router = APIRouter(prefix="/queries", tags=["queries"])
compliance_router = APIRouter(prefix="/compliance", tags=["compliance"])

_query_service = QueryService()
_compliance_service = ComplianceService()


# -------------------------------------------------------------- documents
@documents_router.get("", response_model=DocumentList)
async def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    status_filter: str | None = Query(None, alias="status"),
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    repo = DocumentRepository(db)
    items, total = await repo.list_documents(page=page, page_size=page_size, status=status_filter)
    return DocumentList(
        items=[DocumentOut.model_validate(d) for d in items],
        total=total, page=page, page_size=page_size,
    )


@documents_router.get("/{document_id}", response_model=DocumentOut)
async def get_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    doc = await DocumentRepository(db).get_document(document_id)
    if doc is None or doc.deleted_at is not None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")
    return DocumentOut.model_validate(doc)


@documents_router.post("/upload", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(require_roles("admin", "compliance")),
):
    from pathlib import Path

    from app.celery_app import ingest_document_task
    from app.config import get_settings
    from app.services.document_service import DocumentService

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Only PDF files are accepted")

    upload_dir = Path(get_settings().raw_pdf_dir) / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid.uuid4().hex}_{Path(file.filename).name}"
    dest.write_bytes(await file.read())

    service = DocumentService()
    doc = await service.register_document(str(dest), original_filename=file.filename)

    repo = DocumentRepository(db)
    job = await repo.create_job(doc.id, "ingest")
    await db.commit()
    task = ingest_document_task.delay(str(doc.id), str(job.id))
    await repo.update_job(job.id, celery_task_id=task.id)
    await db.commit()
    return DocumentOut.model_validate(doc)


@documents_router.post("/{document_id}/reprocess", response_model=ReprocessResponse)
async def reprocess_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(require_roles("admin", "compliance")),
):
    from app.celery_app import ingest_document_task

    repo = DocumentRepository(db)
    doc = await repo.get_document(document_id)
    if doc is None or doc.deleted_at is not None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found")

    job = await repo.create_job(document_id, "reprocess")
    await db.commit()
    task = ingest_document_task.delay(str(document_id), str(job.id))
    await repo.update_job(job.id, celery_task_id=task.id)
    await db.commit()
    log.info("api.reprocess_queued", doc_id=str(document_id), task_id=task.id)
    return ReprocessResponse(document_id=document_id, job_id=job.id, celery_task_id=task.id)


# ----------------------------------------------------------------- queries
@queries_router.post("", response_model=QueryResponse)
async def run_query(
    body: QueryRequest,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    return await _query_service.query(db, body)


@queries_router.post("/answer", response_model=AnswerResponse)
async def run_answer(
    body: AnswerRequest,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    """Retrieve + synthesize a cited natural-language answer via Cloudflare
    Workers AI. Returns the answer plus the numbered source chunks it cites.
    If generation is unavailable (no credentials / API error), retrieval
    results are still returned with answer_status != 'ok'."""
    return await _query_service.answer(db, body)


@queries_router.post("/compare", response_model=CompareResponse)
async def run_compare(
    body: CompareRequest,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    """Cross-regulation comparison: retrieve relevant passages from each named
    regulation separately, then synthesize a structured comparison citing each
    regulation's sources as [CODE:n]. Answers questions like 'How do KYC rules
    differ between NBFCs and UCBs?'."""
    return await _query_service.compare(db, body)


@queries_router.get("/regulation-codes")
async def regulation_codes(
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(get_current_user),
):
    """List the regulation codes present in the corpus, for the compare picker."""
    from sqlalchemy import select

    from app.models import Regulation

    rows = (await db.execute(
        select(Regulation.code, Regulation.title).order_by(Regulation.code)
    )).all()
    return [{"code": c, "title": t} for c, t in rows]


# -------------------------------------------------------------- compliance
@compliance_router.post("/gap-report", response_model=GapReport)
async def gap_report(
    body: GapReportRequest,
    db: AsyncSession = Depends(get_db),
    user: dict = Depends(require_roles("admin", "compliance")),
):
    if not body.regulation_ids:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "regulation_ids required")
    return await _compliance_service.gap_report(db, body.regulation_ids, body.doc_ids)


# ------------------------------------------------------------------ health
@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health(db: AsyncSession = Depends(get_db)):
    services: dict[str, str] = {}

    try:
        from sqlalchemy import text
        await db.execute(text("SELECT 1"))
        services["postgres"] = "up"
    except Exception:
        services["postgres"] = "down"

    try:
        from app.auth.security import get_redis
        await get_redis().ping()
        services["redis"] = "up"
    except Exception:
        services["redis"] = "down"

    try:
        from app.services.vector_store import VectorStore
        VectorStore._get_client().get_collections()
        services["qdrant"] = "up"
    except Exception:
        services["qdrant"] = "down"

    try:
        from app.services.graph_builder import GraphBuilder
        GraphBuilder._get_driver().verify_connectivity()
        services["neo4j"] = "up"
    except Exception:
        services["neo4j"] = "down"

    overall = "ok" if all(v == "up" for v in services.values()) else "degraded"
    return HealthResponse(status=overall, services=services)


@router.get("/health/graph-stats", tags=["health"])
async def graph_stats(
    as_of: str | None = None,
    user: dict = Depends(require_roles("admin", "compliance")),
):
    """Graph health & data-quality snapshot (KG review §11/§12) plus, when
    ``as_of`` (ISO date) is given, the documents in force at that instant
    (temporal versioning, §9). Useful for monitoring supernodes, orphan
    chunks, and isolated entities after each ingestion batch."""
    from app.services.graph_builder import GraphBuilder

    gb = GraphBuilder()
    try:
        stats = gb.graph_stats()
        if as_of is not None:
            stats["documents_in_force"] = gb.active_documents(as_of)
        return stats
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:300]}


@router.post("/admin/rebuild-communities", tags=["admin"])
async def rebuild_communities(
    min_edge_count: int = 1,
    min_community_size: int = 2,
    user: dict = Depends(require_roles("admin", "compliance")),
):
    """Trigger a rebuild of the Topic Community layer (Entities --belongs_to-->
    Topic Communities) over the entity co-occurrence graph. Runs asynchronously
    on the analytics queue — returns the Celery task id. Run after an ingestion
    batch; it's a global computation, not per-document."""
    from app.celery_app import rebuild_communities_task

    result = rebuild_communities_task.apply_async(
        args=[min_edge_count, min_community_size], queue="analytics"
    )
    return {"status": "queued", "task_id": result.id}


router.include_router(documents_router)
router.include_router(queries_router)
router.include_router(compliance_router)