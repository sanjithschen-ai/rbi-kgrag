"""DocumentService — orchestrates the sequential ingestion pipeline:

PENDING → EXTRACTING → CHUNKING → EMBEDDING → INDEXING_GRAPH → COMPLETED
                                                            ↘ FAILED

All stages are async; the Celery task bridges via app.celery_app._run_async,
which guarantees a fresh event loop per task and disposes the engine before
the loop closes.

Chunking is parent-child ('small-to-big'): heading-bounded PARENT sections are
stored as the LLM/context unit, and the CHILD sentence windows beneath them are
what get embedded + keyword-indexed. Only children are embedded; the graph is
built at the parent level so vector/keyword/graph legs all merge on the parent
hierarchical id.
"""
from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path

import structlog

from app.database import get_session_factory
from app.models import Chunk, Document, DocumentStatus, ExtractedEntity
from app.repositories.document_repository import DocumentRepository
from app.services.embedding_service import EmbeddingService
from app.services.entity_extractor import EntityExtractor
from app.services.entity_resolver import EntityResolver
from app.services.graph_builder import (
    NODE_SUPPRESSED_ENTITY_TYPES,
    GraphBuilder,
    chunk_display_name,
)
from app.services.parent_child_chunker import ChildChunk, ParentChildChunker
from app.services.pdf_extractor import PdfExtractionError, PDFExtractor
from app.services.vector_store import VectorPoint, VectorStore

log = structlog.get_logger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class DocumentService:
    def __init__(self):
        self.pdf_extractor = PDFExtractor()
        self.embedding_service = EmbeddingService()
        self.chunker = ParentChildChunker()          # structural; no embedder dependency
        self.entity_extractor = EntityExtractor()
        self.entity_resolver = EntityResolver()
        self.vector_store = VectorStore()
        self.graph = GraphBuilder()

    # -------------------------------------------------------- registration
    async def register_document(
        self,
        file_path: str,
        original_filename: str | None = None,
        tags: dict | None = None,
    ) -> Document:
        """Stage 1 — create record (status=pending), checksum, dedupe."""
        path = Path(file_path)
        checksum = sha256_file(path)
        factory = get_session_factory()
        async with factory() as session:
            repo = DocumentRepository(session)
            existing = await repo.get_by_checksum(checksum)
            if existing:
                log.info("document.duplicate_skipped", checksum=checksum, doc_id=str(existing.id))
                return existing
            doc = await repo.create_document(
                filename=path.name,
                original_filename=original_filename or path.name,
                file_path=str(path.resolve()),
                file_size_bytes=path.stat().st_size,
                checksum_sha256=checksum,
                status=DocumentStatus.PENDING.value,
                tags=tags or {},
            )
            await session.commit()
            log.info("document.registered", doc_id=str(doc.id), filename=path.name)
            return doc

    # ------------------------------------------------------------ pipeline
    async def process_document(self, document_id: uuid.UUID, job_id: uuid.UUID | None = None) -> None:
        factory = get_session_factory()
        async with factory() as session:
            repo = DocumentRepository(session)
            doc = await repo.get_document(document_id)
            if doc is None:
                raise ValueError(f"Document {document_id} not found")
            if job_id:
                await repo.mark_job_running(job_id)
                await session.commit()

        try:
            extraction, folder_code = await self._stage_extract(document_id)
            chunks = await self._stage_chunk(document_id, extraction, folder_code)
            await self._stage_embed(document_id, chunks)
            await self._stage_graph(document_id, chunks, extraction)
            await self._finish(document_id, job_id, error=None)
        except (PdfExtractionError, FileNotFoundError) as exc:
            # Permanent, unrecoverable: a corrupt/missing PDF will fail every
            # retry identically. Mark the document failed and DON'T re-raise,
            # so Celery's autoretry doesn't loop on it. Operators can fix the
            # source file and requeue via reprocess_all.py.
            log.error("document.permanent_failure", doc_id=str(document_id), error=str(exc)[:300])
            await self._finish(document_id, job_id, error=f"permanent: {exc}")
        except Exception as exc:
            # Transient (DB blip, OOM, network): mark failed and re-raise so
            # Celery retries with backoff.
            log.exception("document.pipeline_failed", doc_id=str(document_id))
            await self._finish(document_id, job_id, error=str(exc))
            raise

    # ------------------------------------------------------------- stages
    async def _stage_extract(self, document_id: uuid.UUID):
        factory = get_session_factory()
        async with factory() as session:
            repo = DocumentRepository(session)
            await repo.set_status(document_id, DocumentStatus.EXTRACTING,
                                  extraction_started_at=_now())
            doc = await repo.get_document(document_id)
            file_path = doc.file_path
            folder_code = (doc.tags or {}).get("category_code")
            await session.commit()

        result = self.pdf_extractor.extract(file_path)
        regs = self.entity_extractor.detect_regulation_codes(result.full_text)
        # Institutional category from the source folder (set by ingest_folder.py)
        # is authoritative — union it with content-derived topic codes so the
        # regulation filter works on both taxonomies.
        if folder_code and folder_code not in regs:
            regs = sorted([*regs, folder_code])

        async with factory() as session:
            repo = DocumentRepository(session)
            await repo.set_status(
                document_id, DocumentStatus.CHUNKING,
                doc_type=result.doc_type, title=result.title, author=result.author,
                page_count=result.page_count, word_count=result.word_count,
                regulations_detected=regs, extraction_completed_at=_now(),
            )
            await session.commit()
        log.info("stage.extract_done", doc_id=str(document_id),
                 pages=result.page_count, type=result.doc_type, regs=regs)
        return result, folder_code

    async def _stage_chunk(self, document_id: uuid.UUID, extraction,
                           folder_code: str | None = None) -> list[Chunk]:
        parents = self.chunker.chunk(
            extraction.pages, is_markdown=getattr(extraction, "is_markdown", False)
        )
        doc_str = str(document_id)

        parent_rows: list[Chunk] = []
        # (parent_index, ChildChunk, child_regs) — children built after parents flush
        child_specs: list[tuple[int, ChildChunk, list[str]]] = []
        for p in parents:
            p_regs = self.entity_extractor.detect_regulation_codes(p.text)
            if folder_code and folder_code not in p_regs:
                p_regs = sorted([*p_regs, folder_code])
            parent_rows.append(Chunk(
                document_id=document_id,
                text=p.text,
                chunk_index=p.parent_index,
                chunk_role="parent",
                hierarchical_id=f"{doc_str}::parent_{p.parent_index}",
                parent_hierarchical_id=None,
                page_numbers=p.page_numbers,
                start_char=p.start_char,
                end_char=p.end_char,
                token_count=p.token_count,
                section_title=p.section_title,
                section_level=p.section_level,
                regulations_mentioned=p_regs,
            ))
            for c in p.children:
                c_regs = self.entity_extractor.detect_regulation_codes(c.text)
                if folder_code and folder_code not in c_regs:
                    c_regs = sorted([*c_regs, folder_code])
                child_specs.append((p.parent_index, c, c_regs))

        factory = get_session_factory()
        async with factory() as session:
            repo = DocumentRepository(session)
            await repo.delete_chunks(document_id)

            # Phase 1: insert parents, flush to obtain their DB ids.
            session.add_all(parent_rows)
            await session.flush()
            pid_by_index = {row.chunk_index: row.id for row in parent_rows}
            phier_by_index = {row.chunk_index: row.hierarchical_id for row in parent_rows}

            # Phase 2: insert children pointing at their parent.
            child_rows = [
                Chunk(
                    document_id=document_id,
                    text=c.text,
                    chunk_index=c.child_index,
                    chunk_role="child",
                    hierarchical_id=f"{doc_str}::child_{c.child_index}",
                    parent_id=pid_by_index[pidx],
                    parent_hierarchical_id=phier_by_index[pidx],
                    page_numbers=c.page_numbers,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    token_count=c.token_count,
                    regulations_mentioned=c_regs,
                )
                for (pidx, c, c_regs) in child_specs
            ]
            session.add_all(child_rows)
            await repo.set_status(document_id, DocumentStatus.EMBEDDING)
            await session.commit()
            rows = await repo.get_chunks(document_id)
        log.info("stage.chunk_done", doc_id=str(document_id),
                 parents=len(parent_rows), children=len(child_rows))
        return rows

    async def _stage_embed(self, document_id: uuid.UUID, chunks: list[Chunk]) -> None:
        factory = get_session_factory()
        async with factory() as session:
            doc = await DocumentRepository(session).get_document(document_id)
            filename = doc.filename

        # Re-ingestion safe: drop stale vectors for this document first
        self.vector_store.delete_by_document(str(document_id))

        # Embed CHILDREN only — parents are context, never a search target.
        children = [c for c in chunks if c.chunk_role == "child"]
        vectors = self.embedding_service.embed_texts([c.text for c in children])
        points = [
            VectorPoint.build(
                vector=vec,
                chunk_id=str(c.id),
                document_id=str(document_id),
                document_filename=filename,
                chunk_text=c.text,
                regulation_codes=c.regulations_mentioned or [],
                page_numbers=c.page_numbers or [],
                section_title=c.section_title,
                hierarchical_id=c.hierarchical_id,
                parent_hierarchical_id=c.parent_hierarchical_id,
            )
            for c, vec in zip(children, vectors, strict=True)
        ]
        self.vector_store.upsert(points)

        async with factory() as session:
            repo = DocumentRepository(session)
            for c, p in zip(children, points, strict=True):
                c.qdrant_point_id = p.point_id
            session.add_all(children)
            await repo.set_status(document_id, DocumentStatus.INDEXING_GRAPH)
            await session.commit()
        log.info("stage.embed_done", doc_id=str(document_id), vectors=len(points))

    async def _stage_graph(self, document_id: uuid.UUID, chunks: list[Chunk], extraction) -> None:
        # Graph nodes are PARENTS: section-level text gives richer triples,
        # co-occurrence and relation context, and uses the same parent
        # hierarchical id the retriever merges on. Children are not graph nodes.
        parents = [c for c in chunks if c.chunk_role == "parent"]

        factory = get_session_factory()
        async with factory() as session:
            doc = await DocumentRepository(session).get_document(document_id)
            filename = doc.filename
            doc_regs = doc.regulations_detected or []
            checksum = doc.checksum_sha256
            doc_type = doc.doc_type
            title = doc.title
            # Temporal versioning (§9): does a prior version of this same
            # circular (same original filename, different checksum) exist?
            prior = await DocumentRepository(session).get_prior_version(
                doc.original_filename or filename, document_id, checksum or ""
            )
            supersedes_id = str(prior.id) if prior else None

        self.graph.ensure_schema()
        self.graph.upsert_regulations(
            [{"code": r, "title": None, "effective_date": None, "tags": []} for r in doc_regs]
        )

        # v2: one Document node per PDF, linked to its Regulation categories
        # via REGULATES. Chunks below link to it via CONTAINS, collapsing the
        # Regulation supernode (KG review §3 — Supernode #1).
        doc_node_id = str(document_id)
        self.graph.upsert_document({
            "document_id": doc_node_id,
            "filename": filename,
            "checksum_sha256": checksum,
            "doc_type": doc_type,
            "title": title,
            "regulation_codes": doc_regs,
            "supersedes_document_id": supersedes_id,
        })
        if supersedes_id:
            log.info("stage.graph_supersedes", doc_id=doc_node_id, supersedes=supersedes_id)

        # Re-ingestion safe: detach previous PARENT graph nodes for this doc
        self.graph.delete_document_graph(
            [f"{document_id}::parent_{i}" for i in range(len(parents) + 50)]
        )

        graph_chunks, entity_rows, graph_entities, all_triples = [], [], [], []
        # Per-document canonical pool feeds the resolver's fuzzy layer, so
        # within one document "Reserve Bank" and "Reserve Bank of India" fold
        # together even if one isn't in the curated alias dictionary.
        known_canonicals: dict[str, set[str]] = {}
        # Accumulate co-occurrence pairs: entities resolved within the same
        # parent become CO_OCCURS_WITH edges (the entity↔entity relationship
        # layer). Capped per parent to avoid quadratic blow-up on entity-dense
        # sections (definition/table pages can have 40+ entities -> 800 pairs).
        cooccurrences: list[dict] = []
        MAX_ENTITIES_PER_CHUNK_FOR_PAIRS = 25
        for c in parents:
            chunk_entity_ids: list[str] = []
            node_id = c.hierarchical_id or str(c.id)
            display_name = chunk_display_name(c.section_title, c.page_numbers, c.chunk_index)
            graph_chunks.append({
                "node_id": node_id,
                "name": display_name,
                "text": c.text[:2000],
                "qdrant_id": None,            # parents aren't embedded
                "page_numbers": c.page_numbers or [],
                "section": c.section_title or "",
                "regulation_codes": (c.regulations_mentioned or []) or doc_regs,
                "filename": filename,
                "document_id": doc_node_id,
                "chunk_index": c.chunk_index,
            })
            entities, triples = self.entity_extractor.extract(c.text)

            # Provenance for obligation triples extracted from this parent
            # (KG review §4: every relationship carries source + confidence).
            # Subject/object are resolved to canonical entities (§12) so that
            # "RBI shall..." and "the Reserve Bank shall..." fold into one edge.
            for t in triples:
                # Skip triples where the extractor couldn't identify a real
                # subject or object. Storing the literal "UNSPECIFIED" makes
                # every such triple fold into one giant junk hub (observed as
                # a 2800-degree supernode). A one-sided obligation isn't a
                # usable edge, so drop it.
                if t.subject == "UNSPECIFIED" or t.obj == "UNSPECIFIED":
                    continue
                subj = self.entity_resolver.resolve(t.subject, "OBLIGATION_PARTY", known_canonicals)
                obj = self.entity_resolver.resolve(t.obj, "OBLIGATION_TARGET", known_canonicals)
                # Also drop if resolution collapsed either side to a too-generic
                # bare noun ("the entity", "it") — same supernode risk.
                if subj.is_generic or obj.is_generic:
                    continue
                known_canonicals.setdefault("OBLIGATION_PARTY", set()).add(subj.canonical_name)
                known_canonicals.setdefault("OBLIGATION_TARGET", set()).add(obj.canonical_name)
                all_triples.append({
                    "subject": t.subject,
                    "subject_canonical_id": subj.canonical_id,
                    "subject_canonical_name": subj.canonical_name,
                    "subject_normalized": subj.canonical_name.lower(),
                    "predicate": t.predicate,
                    "obj": t.obj,
                    "object_canonical_id": obj.canonical_id,
                    "object_canonical_name": obj.canonical_name,
                    "object_normalized": obj.canonical_name.lower(),
                    "sentence": t.sentence,
                    "confidence": t.confidence,
                    "source_document": filename,
                    "source_chunk_id": node_id,
                    "extraction_method": "dependency_parse_obligation_verb",
                })

            for e in entities:
                # Persist ALL extracted entities (incl. suppressed types) to
                # Postgres for full-text/metadata search — only the graph
                # node creation is filtered (KG review §1: drop CARDINAL,
                # MONEY, DATE, etc. as standalone nodes).
                entity_rows.append(ExtractedEntity(
                    document_id=document_id,
                    chunk_id=c.id,
                    neo4j_node_id=node_id,
                    surface_text=e.surface_text[:512],
                    normalized_text=e.normalized_text[:512],
                    entity_type=e.entity_type,
                    confidence=e.confidence,
                    context_sentence=e.context_sentence,
                ))
                if e.entity_type in NODE_SUPPRESSED_ENTITY_TYPES:
                    continue
                resolved = self.entity_resolver.resolve(
                    e.surface_text, e.entity_type, known_canonicals
                )
                # Skip entities that resolve to a too-generic bare noun
                # ("the company", "bank") — they add supernode noise without
                # disambiguating anything (KG review §1, §3).
                if resolved.is_generic:
                    continue
                known_canonicals.setdefault(e.entity_type, set()).add(resolved.canonical_name)
                if resolved.canonical_id not in chunk_entity_ids:
                    chunk_entity_ids.append(resolved.canonical_id)
                graph_entities.append({
                    "chunk_node_id": node_id,
                    "canonical_id": resolved.canonical_id,
                    "canonical_name": resolved.canonical_name,
                    "surface_text": e.surface_text[:512],
                    "normalized_text": e.normalized_text[:512],
                    "entity_type": e.entity_type,
                    "confidence": e.confidence,
                    "source_document": filename,
                    "source_chunk_id": node_id,
                    "extraction_method": "spacy_entity_ruler" if e.entity_type in {
                        "REGULATION", "FINANCIAL_METRIC", "ORGANIZATION", "REGULATORY_CODE",
                        "DIRECTIVE", "FRAMEWORK", "REGULATED_ENTITY",
                    } else "spacy_statistical_ner",
                })

            # Generate co-occurrence pairs for entities sharing this parent.
            ids = chunk_entity_ids[:MAX_ENTITIES_PER_CHUNK_FOR_PAIRS]
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    cooccurrences.append({
                        "a_canonical_id": ids[i],
                        "b_canonical_id": ids[j],
                        "chunk_node_id": node_id,
                        "weight": 1.0,
                    })

        self.graph.upsert_chunks(graph_chunks)
        self.graph.upsert_entities(graph_entities)
        self.graph.upsert_obligation_triples(all_triples)
        self.graph.upsert_cooccurrences(cooccurrences)

        async with factory() as session:
            repo = DocumentRepository(session)
            await repo.replace_entities(document_id, entity_rows)
            for c, g in zip(parents, graph_chunks, strict=True):
                c.neo4j_node_id = g["node_id"]
            session.add_all(parents)
            await session.commit()
        log.info("stage.graph_done", doc_id=str(document_id),
                 entities=len(entity_rows), triples=len(all_triples))

    async def _finish(self, document_id: uuid.UUID, job_id: uuid.UUID | None, error: str | None) -> None:
        factory = get_session_factory()
        async with factory() as session:
            repo = DocumentRepository(session)
            if error:
                await repo.set_status(document_id, DocumentStatus.FAILED)
            else:
                await repo.set_status(document_id, DocumentStatus.COMPLETED,
                                      indexing_completed_at=_now())
            if job_id:
                await repo.mark_job_done(job_id, error=error)
            await session.commit()
        log.info("document.finished", doc_id=str(document_id), error=bool(error))