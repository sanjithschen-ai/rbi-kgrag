"""QueryService — the /api/v1/queries entry point."""
from __future__ import annotations

import asyncio
import time

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.schemas import (
    AnswerRequest,
    AnswerResponse,
    CompareRequest,
    CompareResponse,
    ComparisonGroup,
    GraphContext,
    QueryRequest,
    QueryResponse,
    RelatedObligation,
    RetrievedChunk,
)
from app.services.hybrid_retriever import HybridRetriever
from app.services.llm_service import LLMService
from app.services.reranker import Reranker

log = structlog.get_logger(__name__)


class QueryService:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()
        self.llm = LLMService()

    async def _retrieve_and_rerank(
        self,
        session: AsyncSession,
        query: str,
        limit: int,
        regulation_codes: list[str] | None,
        use_keyword: bool,
        use_graph: bool,
    ):
        """Shared by query(), answer(), and compare(): run the three retrieval
        legs, then cross-encoder rerank the fusion-top-N. Returns
        (top_candidates, graph_ctx)."""
        candidates, graph_ctx = await self.retriever.retrieve(
            session,
            query,
            regulation_codes=regulation_codes,
            use_keyword=use_keyword,
            use_graph=use_graph,
        )
        # The CPU cross-encoder is the latency bottleneck (~1s/candidate on
        # bge-reranker-large). The fusion step already ranks candidates well,
        # so only rerank the most promising fusion-top-N rather than all ~70 —
        # this cuts query time several-fold with negligible quality loss.
        # Runs via asyncio.to_thread: rerank() is a synchronous, blocking
        # sentence-transformers call — without offloading it to a thread it
        # would freeze the event loop (and every other in-flight request)
        # for the full duration, worse on model cold-start.
        settings = get_settings()
        rerank_pool = getattr(settings, "rerank_candidates", 20)
        pruned = sorted(candidates, key=lambda c: c.score, reverse=True)[:rerank_pool]
        top = await asyncio.to_thread(
            self.reranker.rerank, query, pruned, min(limit, settings.rerank_top_k)
        )
        return top, graph_ctx

    @staticmethod
    def _to_retrieved_chunks(top) -> list[RetrievedChunk]:
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_filename=c.document_filename,
                section_title=c.section_title,
                page_numbers=c.page_numbers,
                regulation_codes=c.regulation_codes,
                text=c.text,
                score=round(c.score, 4),
                sources=sorted(c.sources),
            )
            for c in top
        ]

    @staticmethod
    def _to_graph_context(graph_ctx: list[dict]) -> list[GraphContext]:
        return [
            GraphContext(
                regulation_code=g.get("code", ""),
                regulation_title=g.get("title"),
                related_obligations=[
                    RelatedObligation(text=o["text"], confidence=o.get("confidence"))
                    for o in (g.get("obligations") or [])
                    if isinstance(o, dict) and o.get("text")
                ],
            )
            for g in graph_ctx
        ]

    async def query(self, session: AsyncSession, req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        top, graph_ctx = await self._retrieve_and_rerank(
            session, req.query, req.limit, req.regulation_codes, req.use_keyword, req.use_graph
        )
        latency = (time.perf_counter() - t0) * 1000
        log.info("query.done", q=req.query[:80], hits=len(top), ms=round(latency, 1))
        return QueryResponse(
            query=req.query,
            chunks=self._to_retrieved_chunks(top),
            graph_context=self._to_graph_context(graph_ctx),
            latency_ms=round(latency, 2),
        )

    async def answer(self, session: AsyncSession, req: AnswerRequest) -> AnswerResponse:
        """Retrieve + synthesize a cited natural-language answer via
        LLMService. Retrieval always succeeds independently of generation —
        if the LLM call fails or credentials are missing, answer_status
        reflects that but the cited source chunks are still returned."""
        t0 = time.perf_counter()
        top, graph_ctx = await self._retrieve_and_rerank(
            session, req.query, req.limit, req.regulation_codes, req.use_keyword, req.use_graph
        )
        chunks = self._to_retrieved_chunks(top)
        result = await self.llm.synthesize(req.query, [c.model_dump() for c in chunks])
        latency = (time.perf_counter() - t0) * 1000
        log.info(
            "answer.done",
            q=req.query[:80],
            hits=len(chunks),
            status=result["status"],
            ms=round(latency, 1),
        )
        return AnswerResponse(
            query=req.query,
            answer=result["answer"],
            answer_status=result["status"],
            answer_error=result["error"],
            model=result["model"],
            chunks=chunks,
            graph_context=self._to_graph_context(graph_ctx),
            latency_ms=round(latency, 2),
        )

    async def compare(self, session: AsyncSession, req: CompareRequest) -> CompareResponse:
        """Retrieve separately per regulation code, then ask the LLM to
        synthesize a structured, per-regulation-cited comparison."""
        t0 = time.perf_counter()
        groups: list[ComparisonGroup] = []
        llm_groups: list[dict] = []
        for code in req.regulation_codes:
            top, _ = await self._retrieve_and_rerank(
                session, req.query, req.limit, [code], use_keyword=True, use_graph=True
            )
            chunks = self._to_retrieved_chunks(top)
            groups.append(ComparisonGroup(regulation_code=code, chunks=chunks))
            llm_groups.append({"code": code, "chunks": [c.model_dump() for c in chunks]})

        result = await self.llm.compare(req.query, llm_groups)
        latency = (time.perf_counter() - t0) * 1000
        log.info(
            "compare.done",
            q=req.query[:80],
            codes=req.regulation_codes,
            status=result["status"],
            ms=round(latency, 1),
        )
        return CompareResponse(
            query=req.query,
            answer=result["answer"],
            answer_status=result["status"],
            answer_error=result["error"],
            model=result["model"],
            groups=groups,
            latency_ms=round(latency, 2),
        )