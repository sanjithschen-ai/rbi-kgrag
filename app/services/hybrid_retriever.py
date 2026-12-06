"""Hybrid retrieval: vector (Qdrant) + keyword (Postgres FTS) + graph (Neo4j),
merged by chunk_id, then cross-encoder reranked."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.repositories.document_repository import DocumentRepository
from app.services.embedding_service import EmbeddingService
from app.services.entity_extractor import EntityExtractor
from app.services.entity_resolver import EntityResolver
from app.services.graph_builder import GraphBuilder
from app.services.vector_store import (
    F_CHUNK_ID,
    F_CHUNK_TEXT,
    F_DOCUMENT_FILENAME,
    F_DOCUMENT_ID,
    F_HIERARCHICAL_ID,
    F_PAGE_NUMBERS,
    F_REGULATION_CODES,
    F_SECTION_TITLE,
    VectorStore,
)

log = structlog.get_logger(__name__)


@dataclass
class Candidate:
    chunk_id: str
    document_id: str
    text: str
    document_filename: str | None = None
    section_title: str | None = None
    page_numbers: list[int] | None = None
    regulation_codes: list[str] | None = None
    score: float = 0.0            # fused RRF score (set during fusion)
    sources: set[str] = field(default_factory=set)
    # Per-leg 1-based ranks for Reciprocal Rank Fusion (KG review §8).
    # Absent leg = no entry; vector_score/graph_confidence retained for tie-breaks.
    ranks: dict[str, int] = field(default_factory=dict)
    vector_score: float = 0.0
    graph_confidence: float = 0.0


# RRF constant — dampens the influence of very high ranks; 60 is the value
# from the original Cormack et al. RRF paper and a robust default.
RRF_K = 60


class HybridRetriever:
    def __init__(self):
        self.embeddings = EmbeddingService()
        self.vectors = VectorStore()
        self.graph = GraphBuilder()
        self.entity_extractor = EntityExtractor()
        self.entity_resolver = EntityResolver()

    async def retrieve(
        self,
        session: AsyncSession,
        query: str,
        regulation_codes: list[str] | None = None,
        use_keyword: bool = True,
        use_graph: bool = True,
    ) -> tuple[list[Candidate], list[dict]]:
        settings = get_settings()
        merged: dict[str, Candidate] = {}

        # ---- leg 1: vector ------------------------------------------------
        # embed_query is a synchronous sentence-transformers call — offload
        # to a thread so a slow/cold-start embed doesn't block every other
        # concurrent request on this event loop.
        qvec = await asyncio.to_thread(self.embeddings.embed_query, query)
        for rank, hit in enumerate(self.vectors.search(qvec, settings.vector_top_k, regulation_codes), start=1):
            # Key candidates on the hierarchical id ("{doc}::chunk_N"), which is
            # the SAME id the graph leg uses as its Neo4j node_id — so a chunk
            # found by both vector and graph merges into one candidate (and gets
            # sources={vector,graph}) instead of appearing twice. Fall back to
            # the raw chunk_id only if hierarchical id is missing.
            cid = hit.get(F_HIERARCHICAL_ID) or hit.get(F_CHUNK_ID)
            if not cid:
                continue
            cand = merged.setdefault(cid, Candidate(
                chunk_id=hit.get(F_CHUNK_ID, cid),
                document_id=hit.get(F_DOCUMENT_ID, ""),
                text=hit.get(F_CHUNK_TEXT, ""),
                document_filename=hit.get(F_DOCUMENT_FILENAME),
                section_title=hit.get(F_SECTION_TITLE),
                page_numbers=hit.get(F_PAGE_NUMBERS),
                regulation_codes=hit.get(F_REGULATION_CODES),
            ))
            cand.vector_score = max(cand.vector_score, float(hit.get("score", 0)))
            cand.ranks["vector"] = min(cand.ranks.get("vector", rank), rank)
            cand.sources.add("vector")

        # ---- leg 2: keyword (websearch_to_tsquery) ------------------------
        if use_keyword:
            repo = DocumentRepository(session)
            try:
                for rank, row in enumerate(await repo.keyword_search(query, settings.keyword_top_k), start=1):
                    cid = row.get("hierarchical_id") or row["chunk_id"]
                    cand = merged.setdefault(cid, Candidate(
                        chunk_id=row["chunk_id"],
                        document_id=row["document_id"],
                        text=row["text"],
                        document_filename=row.get("document_filename"),
                        section_title=row.get("section_title"),
                        page_numbers=row.get("page_numbers"),
                        regulation_codes=row.get("regulations_mentioned"),
                    ))
                    cand.ranks["keyword"] = min(cand.ranks.get("keyword", rank), rank)
                    cand.sources.add("keyword")
            except Exception as exc:
                log.warning("retrieval.keyword_leg_failed", error=str(exc)[:200])

        # ---- leg 3: graph traversal ---------------------------------------
        graph_context: list[dict] = []
        if use_graph:
            try:
                # Resolve query entities to canonical names so a query for
                # "RBI" matches the stored canonical "Reserve Bank of India"
                # node (entity resolution, KG review §12).
                query_entities = []
                for e in self.entity_extractor.extract(query)[0]:
                    resolved = self.entity_resolver.resolve(e.surface_text, e.entity_type)
                    if not resolved.is_generic:
                        query_entities.append(resolved.canonical_name)
                codes = regulation_codes or self.entity_extractor.detect_regulation_codes(query)
                if codes:
                    graph_context = self.graph.regulation_context(codes)
                if query_entities:
                    for rank, row in enumerate(self.graph.chunks_for_entities(query_entities, limit=20), start=1):
                        cid = row.get("node_id")
                        if not cid:
                            continue
                        cand = merged.setdefault(cid, Candidate(
                            chunk_id=cid,
                            document_id="",
                            text=row.get("text") or "",
                            document_filename=row.get("filename"),
                            section_title=row.get("name"),
                            page_numbers=row.get("page_numbers"),
                        ))
                        cand.sources.add("graph")
                        cand.graph_confidence = max(cand.graph_confidence, float(row.get("confidence") or 0.5))
                        cand.ranks["graph"] = min(cand.ranks.get("graph", rank), rank)
            except Exception as exc:
                log.warning("retrieval.graph_leg_failed", error=str(exc)[:200])

        # ---- fusion: Reciprocal Rank Fusion (KG review §8) ----------------
        # RRF is rank-based, so it's robust to the three legs producing scores
        # on incomparable scales (cosine similarity vs ts_rank vs graph
        # confidence). The graph leg's contribution is additionally weighted
        # by its MENTIONS_ENTITY confidence (KG review §4) so a low-confidence
        # entity match contributes less even at the same rank. A small
        # multi-source bonus rewards chunks that surfaced in more than one leg.
        for cand in merged.values():
            rrf = 0.0
            for leg, rank in cand.ranks.items():
                weight = cand.graph_confidence if leg == "graph" else 1.0
                rrf += weight * (1.0 / (RRF_K + rank))
            if len(cand.sources) > 1:
                rrf *= 1.0 + 0.1 * (len(cand.sources) - 1)
            cand.score = rrf

        ranked = sorted(merged.values(), key=lambda c: c.score, reverse=True)
        log.info("retrieval.merged", candidates=len(ranked),
                 multi_source=sum(1 for c in ranked if len(c.sources) > 1))
        return ranked, graph_context