"""FastAPI application entrypoint for the RBI Compliance KG-RAG Platform."""
from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.auth.auth_router import router as auth_router
from app.config import get_settings
from app.database import dispose_engine
from app.routers import router as api_router

settings = get_settings()


def configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


configure_logging()
log = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: best-effort bootstrap of Qdrant collection + Neo4j schema.

    Shutdown: dispose the SQLAlchemy async engine on the app's event loop so
    asyncpg connections are closed on the loop that created them.
    """
    # --- startup (best effort: don't crash API if a dependency is still booting) ---
    try:
        from app.services.vector_store import VectorStore

        VectorStore().ensure_collection()
        log.info("startup.qdrant_collection_ready", collection=settings.qdrant_collection_name)
    except Exception as exc:  # noqa: BLE001
        log.warning("startup.qdrant_bootstrap_failed", error=str(exc))

    try:
        from app.services.graph_builder import GraphBuilder

        gb = GraphBuilder()
        gb.ensure_schema()
        # NOTE: do not close() here — the driver is a long-lived singleton
        # shared by the query path. Closing it at startup left a dead driver
        # that made every graph retrieval leg fail with "Driver closed".
        log.info("startup.neo4j_schema_ready")
    except Exception as exc:  # noqa: BLE001
        log.warning("startup.neo4j_bootstrap_failed", error=str(exc))

    # Warm the query-time ML models (bge-m3 embedder + bge-reranker-large)
    # now, on a background thread, instead of letting them lazy-load on
    # whichever request happens to arrive first. Both are synchronous,
    # blocking calls (sentence-transformers has no async API) — running
    # them via asyncio.to_thread keeps the event loop free for other
    # startup work and for health checks that come in while warmup is
    # still in flight. Previously the first search after any restart paid
    # this cold-start cost (potentially minutes on a slow disk/volume) and
    # blocked EVERY concurrent request, not just that one.
    import time

    try:
        from app.services.embedding_service import EmbeddingService

        t0 = time.monotonic()
        await asyncio.to_thread(EmbeddingService().embed_query, "warmup")
        log.info("startup.embedding_model_ready", seconds=round(time.monotonic() - t0, 1))
    except Exception as exc:  # noqa: BLE001
        log.warning("startup.embedding_warmup_failed", error=str(exc))

    try:
        from app.services.reranker import Reranker

        t0 = time.monotonic()
        # NOTE: previously called Reranker().rerank("warmup", [], 1) — with an
        # empty candidate list, _apply() returns immediately on
        # `if not candidates: return []` and NEVER reaches _get_model().
        # That made this warmup a complete no-op (hence the suspiciously
        # instant "0.0s" every startup) and left the local/CPU fallback path
        # cold-loading on every real query instead of just once at boot.
        await asyncio.to_thread(Reranker._get_model)
        log.info("startup.reranker_ready", seconds=round(time.monotonic() - t0, 1))
    except Exception as exc:  # noqa: BLE001
        log.warning("startup.reranker_warmup_failed", error=str(exc))

    # Third lazy-loaded model in the query path: EntityExtractor loads spaCy's
    # en_core_web_lg on first use, and it's called on every query (the graph
    # retrieval leg extracts entities from the question text), not just
    # during ingestion. Same cold-start cost as the two above if left
    # unwarmed — this is what showed up as a mid-request "spacy.loaded" log
    # line adding tens of seconds to someone's first real search.
    try:
        from app.services.entity_extractor import EntityExtractor

        t0 = time.monotonic()
        await asyncio.to_thread(EntityExtractor().extract, "warmup")
        log.info("startup.spacy_ready", seconds=round(time.monotonic() - t0, 1))
    except Exception as exc:  # noqa: BLE001
        log.warning("startup.spacy_warmup_failed", error=str(exc))

    log.info("startup.complete", app=settings.app_name, env=settings.environment)
    yield
    # --- shutdown ---
    await dispose_engine()
    log.info("shutdown.engine_disposed")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Production KG-RAG platform for RBI regulatory compliance: hybrid "
        "vector + keyword + knowledge-graph retrieval over RBI Master "
        "Directions, Notifications, and Circulars."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus instrumentation is set up AFTER routers are included (below), so
# the instrumentator sees the fully-built route table. Instrumenting before
# include_router leaves it with unresolved _IncludedRouter entries that lack a
# .path attribute, which then crashes _get_handler on every request.

API_PREFIX = settings.api_prefix
app.include_router(auth_router, prefix=API_PREFIX)
app.include_router(api_router, prefix=API_PREFIX)


# Prometheus instrumentation (exposes /metrics). Registered here — AFTER all
# routers are included — so it reflects on the complete route table. A failure
# to instrument must never break the API, so it's fully guarded.
try:
    from prometheus_fastapi_instrumentator import Instrumentator

    # Defensive patch: some prometheus-fastapi-instrumentator versions assume
    # every route object has a `.path` attribute and crash on included
    # sub-routers (`_IncludedRouter`), raising AttributeError inside the
    # middleware on EVERY request. Wrap the resolver so any route lacking
    # `.path` is skipped instead of crashing the request.
    from prometheus_fastapi_instrumentator import routing as _pfi_routing

    _orig_get_route_name = _pfi_routing._get_route_name

    def _safe_get_route_name(scope, routes):  # noqa: ANN001
        try:
            return _orig_get_route_name(scope, [r for r in routes if hasattr(r, "path")])
        except Exception:  # noqa: BLE001
            return None

    _pfi_routing._get_route_name = _safe_get_route_name

    Instrumentator(
        should_group_status_codes=True,
        excluded_handlers=["/metrics", f"{settings.api_prefix}/health"],
    ).instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
except Exception as exc:  # noqa: BLE001  pragma: no cover
    log.warning("metrics.instrumentation_unavailable", error=str(exc))


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": f"{API_PREFIX}/health",
    }