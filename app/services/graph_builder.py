"""Neo4j knowledge graph builder.

Schema (v2 — Document layer + provenance):
    (Regulation)-[:REGULATES]->(Document)-[:CONTAINS]->(Chunk)
    (Chunk)-[:GOVERNED_BY]->(Regulation)                    # kept for 1-hop convenience
    (Chunk)-[:MENTIONS_ENTITY {confidence_score, ...}]->(Entity)
    (Entity)-[:REQUIRES {confidence_score, source_chunk_id, ...}]->(Entity)
    (Regulation)-[:APPLIES_TO]->(Entity)

Every relationship created by upsert_* methods below carries a provenance
block (confidence_score, source_document, source_chunk_id, extraction_method,
created_at/updated_at) so the graph is auditable back to a specific
chunk/document/page and so the hybrid retriever can weight graph hits by
confidence.

Notes:
* Document layer is the v2 addition — collapses the Regulation supernode by
  inserting one node per source PDF between Regulation and its ~50 chunks.
  333 docs across 22 categories means Regulation node degree drops from
  O(total chunks in category) to O(documents in category), typically 10-20.
* Noise entity types (CARDINAL, raw MONEY/DATE/...) are NOT created as
  nodes — document_service.py filters these before calling upsert_entities;
  upsert_entities also re-checks NODE_SUPPRESSED_ENTITY_TYPES as
  defense-in-depth.
* Chunk nodes carry a human-readable ``name`` ("Section 5 — KYC, p. 3"), never
  raw UUIDs, so the Neo4j browser is actually usable.
* Relationship folding: upsert_obligation_triples and upsert_entities MERGE
  on the (subject)-[:REQUIRES]->(object) / (Chunk)-[:MENTIONS_ENTITY]->(Entity)
  pair and increment occurrence_count + recompute a running-average
  confidence, rather than creating a parallel edge per occurrence. This is
  the primary defense against high-frequency entities ("Reserve Bank of
  India", "the Board") becoming supernodes as the corpus grows.
"""
from __future__ import annotations

from datetime import datetime, timezone

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)

# Standardize RBI department/institution names appearing in circulars
RBI_DEPARTMENTS = {
    "dor": "Department of Regulation",
    "dbr": "Department of Banking Regulation",
    "dbod": "Department of Banking Operations and Development",
    "dnbr": "Department of Non-Banking Regulation",
    "dpss": "Department of Payment and Settlement Systems",
    "dcm": "Department of Currency Management",
    "fiu-ind": "Financial Intelligence Unit - India",
}

SEMANTIC_RELS = {
    "REQUIRES", "DEFINES", "HAS_PENALTY", "HAS_DEADLINE",
    "ADDRESSES_RISK", "APPLIES_TO", "REFERENCES", "GOVERNED_BY",
    "REGULATES", "CONTAINS", "MENTIONS_ENTITY",
}

# Entity types that, per the KG best-practice review, should never become
# standalone Entity nodes — they are noise (bare numbers, raw dates/amounts
# extracted by spaCy's general NER) and are kept as chunk-level metadata only.
NODE_SUPPRESSED_ENTITY_TYPES = {
    "CARDINAL", "MONETARY_AMOUNT", "DATE", "PERCENTAGE", "ORDINAL", "QUANTITY", "TIME",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class GraphBuilder:
    _driver = None
    _schema_ready = False  # process-level guard: ensure_schema runs once

    @classmethod
    def _get_driver(cls):
        if cls._driver is None:
            from neo4j import GraphDatabase

            s = get_settings()
            cls._driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))
        return cls._driver

    # ------------------------------------------------------------- schema
    def ensure_schema(self, force: bool = False) -> None:
        # Constraints/indexes are created with IF NOT EXISTS, so re-running is
        # safe — but Neo4j emits an INFO "already exists" notification for each
        # statement every time, which floods the worker logs (one batch per
        # document). Guard so it runs once per process; pass force=True to
        # bypass (e.g. a dedicated migration/bootstrap call).
        if GraphBuilder._schema_ready and not force:
            return
        stmts = [
            # --- uniqueness constraints (entity resolution + idempotent MERGE) ---
            "CREATE CONSTRAINT unique_regulation_code IF NOT EXISTS "
            "FOR (r:Regulation) REQUIRE r.code IS UNIQUE",
            "CREATE CONSTRAINT unique_document_id IF NOT EXISTS "
            "FOR (d:Document) REQUIRE d.document_id IS UNIQUE",
            "CREATE CONSTRAINT unique_chunk_node_id IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.node_id IS UNIQUE",
            "CREATE CONSTRAINT unique_entity_canonical_id IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.canonical_id IS UNIQUE",
            # --- lookup indexes (KG review §6, §12 indexing strategy) ---
            "CREATE INDEX entity_normalized IF NOT EXISTS "
            "FOR (e:Entity) ON (e.normalized_text)",
            "CREATE INDEX entity_type_idx IF NOT EXISTS "
            "FOR (e:Entity) ON (e.entity_type)",
            "CREATE INDEX entity_canonical_name IF NOT EXISTS "
            "FOR (e:Entity) ON (e.canonical_name)",
            "CREATE INDEX document_checksum IF NOT EXISTS "
            "FOR (d:Document) ON (d.checksum_sha256)",
            "CREATE INDEX document_filename IF NOT EXISTS "
            "FOR (d:Document) ON (d.filename)",
            "CREATE INDEX chunk_qdrant_id IF NOT EXISTS "
            "FOR (c:Chunk) ON (c.qdrant_id)",
            # --- temporal indexes (KG review §9 — versioned compliance) ---
            "CREATE INDEX document_valid_to IF NOT EXISTS "
            "FOR (d:Document) ON (d.valid_to)",
            "CREATE INDEX document_version IF NOT EXISTS "
            "FOR (d:Document) ON (d.version)",
            # --- full-text index for entity surface forms (browser/search) ---
            "CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS "
            "FOR (e:Entity) ON EACH [e.canonical_name, e.surface_text]",
        ]
        with self._get_driver().session() as session:
            for stmt in stmts:
                try:
                    session.run(stmt)
                except Exception as exc:  # noqa: BLE001
                    # Fulltext index syntax differs across Neo4j minor versions;
                    # never let an optional index block schema bootstrap.
                    log.warning("neo4j.schema_stmt_skipped", error=str(exc)[:160])
        GraphBuilder._schema_ready = True
        log.info("neo4j.schema_ensured")

    # ------------------------------------------------------------ writers
    def upsert_regulations(self, regulations: list[dict]) -> None:
        """regulations: [{code, title, effective_date, tags}]"""
        if not regulations:
            return
        cypher = """
        UNWIND $rows AS row
        MERGE (r:Regulation {code: row.code})
        SET r.title = coalesce(row.title, r.title),
            r.effective_date = coalesce(row.effective_date, r.effective_date),
            r.tags = coalesce(row.tags, r.tags)
        """
        self._run_with_apoc_fallback(cypher, rows=regulations)

    def upsert_document(self, document: dict) -> None:
        """document: {document_id, filename, checksum_sha256, doc_type, title,
                       regulation_codes: [...], version, supersedes_document_id}

        Creates ONE Document node and links it to its Regulation categories
        via REGULATES. This is the v2 layer that sits between the
        (potentially high-degree) Regulation node and the ~50 Chunk nodes
        belonging to this PDF — see module docstring.

        Temporal versioning (KG review §9): each Document carries
        ``valid_from``/``valid_to``/``version``. ``valid_to = null`` means the
        version is currently in force. When a new version supersedes an older
        one (caller passes ``supersedes_document_id``), the older node's
        ``valid_to`` is stamped and a ``(:Document)-[:SUPERSEDES]->(:Document)``
        edge records the lineage, so point-in-time compliance queries
        ("what applied on 2023-01-01?") remain answerable.
        """
        cypher = """
        MERGE (d:Document {document_id: $document_id})
        SET d.filename = $filename,
            d.checksum_sha256 = $checksum_sha256,
            d.doc_type = $doc_type,
            d.title = coalesce($title, d.title),
            d.version = coalesce($version, d.version, 1),
            d.valid_from = coalesce(d.valid_from, $now),
            d.valid_to = null,
            d.updated_at = $now,
            d.created_at = coalesce(d.created_at, $now)
        WITH d
        UNWIND coalesce($regulation_codes, []) AS code
        MERGE (r:Regulation {code: code})
        MERGE (r)-[rel:REGULATES]->(d)
        SET rel.created_at = coalesce(rel.created_at, $now),
            rel.updated_at = $now
        WITH d
        OPTIONAL MATCH (prev:Document {document_id: $supersedes_document_id})
        FOREACH (_ IN CASE WHEN prev IS NULL OR $supersedes_document_id IS NULL
                           THEN [] ELSE [1] END |
            SET prev.valid_to = $now
            MERGE (d)-[s:SUPERSEDES]->(prev)
            SET s.created_at = coalesce(s.created_at, $now)
        )
        """
        with self._get_driver().session() as session:
            session.run(
                cypher,
                document_id=document["document_id"],
                filename=document.get("filename"),
                checksum_sha256=document.get("checksum_sha256"),
                doc_type=document.get("doc_type"),
                title=document.get("title"),
                regulation_codes=document.get("regulation_codes") or [],
                version=document.get("version"),
                supersedes_document_id=document.get("supersedes_document_id"),
                now=now_iso(),
            )

    def upsert_chunks(self, chunks: list[dict]) -> None:
        """chunks: [{node_id, name, text, qdrant_id, page_numbers, section,
                     regulation_codes: [..], filename, document_id, chunk_index}]

        Creates Chunk nodes + a CONTAINS edge from the parent Document (if a
        Document node with matching document_id exists — call
        upsert_document first) + GOVERNED_BY edges to each regulation, kept
        for 1-hop "which chunks govern X" convenience queries.
        """
        if not chunks:
            return
        cypher = """
        UNWIND $rows AS row
        MERGE (c:Chunk {node_id: row.node_id})
        SET c.name = row.chunk_id,
            c.chunk_id = row.chunk_id,
            c.section_label = row.name,
            c.text = row.text,
            c.qdrant_id = row.qdrant_id,
            c.page_numbers = row.page_numbers,
            c.section = row.section,
            c.filename = row.filename,
            c.chunk_index = row.chunk_index,
            c.updated_at = row.now
        WITH c, row
        UNWIND coalesce(row.regulation_codes, []) AS code
        MERGE (r:Regulation {code: code})
        MERGE (c)-[g:GOVERNED_BY]->(r)
        SET g.updated_at = row.now
        WITH c, row
        OPTIONAL MATCH (d:Document {document_id: row.document_id})
        FOREACH (_ IN CASE WHEN d IS NULL THEN [] ELSE [1] END |
            MERGE (d)-[cont:CONTAINS]->(c)
            SET cont.created_at = coalesce(cont.created_at, row.now),
                cont.updated_at = row.now,
                cont.source_document = row.filename
        )
        """
        now = now_iso()
        for row in chunks:
            row.setdefault("now", now)
            row.setdefault("document_id", None)
            row.setdefault("chunk_index", None)
            # Short, readable chunk id for the Neo4j node caption — the part
            # after "::" in the hierarchical node_id (e.g. "chunk_3"). Falls
            # back to the full node_id if there's no separator.
            nid = row.get("node_id", "")
            row.setdefault("chunk_id", nid.split("::")[-1] if "::" in nid else nid)
        self._run_with_apoc_fallback(cypher, rows=chunks)

    def upsert_entities(self, entities: list[dict]) -> None:
        """entities: [{chunk_node_id, surface_text, normalized_text,
                       entity_type, confidence, source_document,
                       source_chunk_id, extraction_method}]

        Creates Entity nodes + (Chunk)-[:MENTIONS_ENTITY {confidence_score,...}]->(Entity).

        Entity types in NODE_SUPPRESSED_ENTITY_TYPES are silently skipped —
        callers (document_service.py) should already filter these, but the
        check here is defense-in-depth so a stray CARDINAL never creates a
        node even if upstream filtering is bypassed.

        Relationship folding: MERGE on (Chunk)-[:MENTIONS_ENTITY]->(Entity)
        means re-extraction of the same chunk updates confidence/timestamps
        in place rather than creating a parallel edge.
        """
        if not entities:
            return
        rows = [e for e in entities if e.get("entity_type") not in NODE_SUPPRESSED_ENTITY_TYPES]
        if not rows:
            return
        cypher = """
        UNWIND $rows AS row
        MERGE (e:Entity {canonical_id: row.canonical_id})
        ON CREATE SET e.canonical_name = row.canonical_name,
                       e.normalized_text = row.normalized_text,
                       e.entity_type = row.entity_type,
                       e.surface_forms = [row.surface_text],
                       e.created_at = row.now
        ON MATCH SET  e.surface_forms =
                          CASE WHEN row.surface_text IN coalesce(e.surface_forms, [])
                               THEN e.surface_forms
                               ELSE coalesce(e.surface_forms, []) + row.surface_text END
        SET e.surface_text = row.canonical_name,
            e.updated_at = row.now
        WITH e, row
        MATCH (c:Chunk {node_id: row.chunk_node_id})
        MERGE (c)-[m:MENTIONS_ENTITY]->(e)
        ON CREATE SET m.created_at = row.now,
                       m.occurrence_count = 1,
                       m.confidence_score = row.confidence
        ON MATCH SET  m.occurrence_count = coalesce(m.occurrence_count, 1) + 1,
                       m.confidence_score = (coalesce(m.confidence_score, row.confidence)
                                              * coalesce(m.occurrence_count, 1) + row.confidence)
                                             / (coalesce(m.occurrence_count, 1) + 1)
        SET m.updated_at = row.now,
            m.source_document = row.source_document,
            m.source_chunk_id = row.source_chunk_id,
            m.extraction_method = row.extraction_method,
            m.surface_text = row.surface_text
        """
        now = now_iso()
        for row in rows:
            row.setdefault("now", now)
            row.setdefault("source_document", None)
            row.setdefault("source_chunk_id", row.get("chunk_node_id"))
            row.setdefault("extraction_method", "spacy_entity_ruler")
            # canonical_id is required for the new MERGE key; fall back to a
            # derived one if a caller hasn't resolved the entity (defensive).
            if not row.get("canonical_id"):
                row["canonical_id"] = f"{row['entity_type']}:{row['normalized_text']}"
            row.setdefault("canonical_name", row.get("surface_text"))
        self._run_with_apoc_fallback(cypher, rows=rows)

    def upsert_obligation_triples(self, triples: list[dict]) -> None:
        """triples: [{subject, predicate, obj, sentence, confidence,
                       source_document, source_chunk_id, extraction_method}]
        predicate becomes a REQUIRES edge with full provenance.

        Relationship folding: MERGE on (subject)-[:REQUIRES]->(object) means
        the same obligation extracted from many chunks/documents folds into
        ONE edge with occurrence_count + a running-average confidence,
        instead of N parallel edges — this is the primary defense against
        high-frequency entities becoming supernodes as the corpus grows.
        """
        if not triples:
            return
        cypher = """
        UNWIND $rows AS row
        MERGE (s:Entity {canonical_id: row.subject_canonical_id})
        ON CREATE SET s.canonical_name = row.subject_canonical_name,
                       s.normalized_text = row.subject_normalized,
                       s.entity_type = 'OBLIGATION_PARTY',
                       s.surface_forms = [row.subject],
                       s.created_at = row.now
        ON MATCH SET  s.surface_forms =
                          CASE WHEN row.subject IN coalesce(s.surface_forms, [])
                               THEN s.surface_forms ELSE coalesce(s.surface_forms, []) + row.subject END
        SET s.surface_text = row.subject_canonical_name
        MERGE (o:Entity {canonical_id: row.object_canonical_id})
        ON CREATE SET o.canonical_name = row.object_canonical_name,
                       o.normalized_text = row.object_normalized,
                       o.entity_type = 'OBLIGATION_TARGET',
                       o.surface_forms = [row.obj],
                       o.created_at = row.now
        ON MATCH SET  o.surface_forms =
                          CASE WHEN row.obj IN coalesce(o.surface_forms, [])
                               THEN o.surface_forms ELSE coalesce(o.surface_forms, []) + row.obj END
        SET o.surface_text = row.object_canonical_name
        MERGE (s)-[rel:REQUIRES]->(o)
        ON CREATE SET rel.created_at = row.now,
                        rel.occurrence_count = 1,
                        rel.confidence_score = row.confidence
        ON MATCH SET   rel.occurrence_count = coalesce(rel.occurrence_count, 1) + 1,
                        rel.confidence_score = (coalesce(rel.confidence_score, row.confidence)
                                                 * coalesce(rel.occurrence_count, 1) + row.confidence)
                                                / (coalesce(rel.occurrence_count, 1) + 1)
        SET rel.predicate = row.predicate,
            rel.sentence = left(row.sentence, 500),
            rel.updated_at = row.now,
            rel.source_document = row.source_document,
            rel.source_chunk_id = row.source_chunk_id,
            rel.extraction_method = row.extraction_method
        """
        now = now_iso()
        for row in triples:
            row.setdefault("now", now)
            row.setdefault("confidence", 0.6)
            row.setdefault("source_document", None)
            row.setdefault("source_chunk_id", None)
            row.setdefault("extraction_method", "dependency_parse_obligation_verb")
            # Defensive fallback if caller didn't resolve (keeps prior behavior)
            if not row.get("subject_canonical_id"):
                row["subject_canonical_id"] = f"OBLIGATION_PARTY:{row['subject'].lower()}"
                row["subject_canonical_name"] = row["subject"]
                row["subject_normalized"] = row["subject"].lower()
            if not row.get("object_canonical_id"):
                row["object_canonical_id"] = f"OBLIGATION_TARGET:{row['obj'].lower()}"
                row["object_canonical_name"] = row["obj"]
                row["object_normalized"] = row["obj"].lower()
        self._run_with_apoc_fallback(cypher, rows=triples)

    def upsert_cooccurrences(self, pairs: list[dict]) -> None:
        """pairs: [{a_canonical_id, b_canonical_id, chunk_node_id, weight}]

        Builds the entity↔entity relationship layer (CO_OCCURS_WITH) requested
        in the target architecture (Entities --connected_by--> Relationships).
        Two entities mentioned in the same chunk are linked; the edge folds
        across all co-mentions, accumulating ``count`` and the set of source
        chunks, so the relationship strength reflects how often the pair
        appears together across the corpus.

        Undirected semantics are emulated by always ordering the pair by
        canonical_id before the MERGE, so (A,B) and (B,A) map to one edge.
        """
        if not pairs:
            return
        # Normalize ordering so the pair is direction-independent
        norm = []
        for p in pairs:
            a, b = p["a_canonical_id"], p["b_canonical_id"]
            if a == b:
                continue
            lo, hi = (a, b) if a <= b else (b, a)
            norm.append({
                "lo": lo, "hi": hi,
                "chunk_node_id": p.get("chunk_node_id"),
                "weight": p.get("weight", 1.0),
                "now": now_iso(),
            })
        if not norm:
            return
        cypher = """
        UNWIND $rows AS row
        MATCH (a:Entity {canonical_id: row.lo})
        MATCH (b:Entity {canonical_id: row.hi})
        MERGE (a)-[rel:CO_OCCURS_WITH]->(b)
        ON CREATE SET rel.count = 1,
                       rel.weight = row.weight,
                       rel.source_chunks = [row.chunk_node_id],
                       rel.created_at = row.now,
                       rel.updated_at = row.now
        ON MATCH SET  rel.count = coalesce(rel.count, 1) + 1,
                       rel.weight = coalesce(rel.weight, 0) + row.weight,
                       rel.source_chunks =
                          CASE WHEN row.chunk_node_id IN coalesce(rel.source_chunks, [])
                               THEN rel.source_chunks
                               ELSE coalesce(rel.source_chunks, []) + row.chunk_node_id END,
                       rel.updated_at = row.now
        """
        self._run_with_apoc_fallback(cypher, rows=norm)

    def fetch_cooccurrence_edges(self, min_count: int = 1) -> list[dict]:
        """Export the entity co-occurrence graph for community detection.
        Returns [{source, target, weight}] keyed by canonical_id."""
        cypher = """
        MATCH (a:Entity)-[r:CO_OCCURS_WITH]->(b:Entity)
        WHERE coalesce(r.count, 1) >= $min_count
        RETURN a.canonical_id AS source, b.canonical_id AS target,
               coalesce(r.weight, r.count, 1.0) AS weight
        """
        with self._get_driver().session() as session:
            return [dict(rec) for rec in session.run(cypher, min_count=min_count)]

    def write_communities(self, assignments: list[dict], algorithm: str = "louvain") -> int:
        """assignments: [{canonical_id, community_id, size, top_terms}]

        Writes the Topic Community layer (Entities --belongs_to--> Topic
        Communities). Creates one TopicCommunity node per community and a
        BELONGS_TO edge from each member entity. Idempotent: clears the prior
        community layer first for a clean recompute.
        """
        if not assignments:
            return 0
        now = now_iso()
        communities: dict[int, dict] = {}
        for a in assignments:
            cid = a["community_id"]
            communities.setdefault(cid, {
                "community_id": cid,
                "size": a.get("size", 0),
                "top_terms": a.get("top_terms", []),
            })
        with self._get_driver().session() as session:
            session.run("MATCH (tc:TopicCommunity) DETACH DELETE tc")
            session.run(
                """
                UNWIND $rows AS row
                MERGE (tc:TopicCommunity {community_id: row.community_id})
                SET tc.name = row.name,
                    tc.size = row.size,
                    tc.top_terms = row.top_terms,
                    tc.algorithm = $algorithm,
                    tc.updated_at = $now
                """,
                rows=[{
                    "community_id": c["community_id"],
                    "name": "Topic " + str(c["community_id"]) + (
                        ": " + ", ".join(c["top_terms"][:3]) if c["top_terms"] else ""
                    ),
                    "size": c["size"],
                    "top_terms": c["top_terms"],
                } for c in communities.values()],
                algorithm=algorithm, now=now,
            )
            session.run(
                """
                UNWIND $rows AS row
                MATCH (e:Entity {canonical_id: row.canonical_id})
                MATCH (tc:TopicCommunity {community_id: row.community_id})
                MERGE (e)-[b:BELONGS_TO]->(tc)
                SET b.updated_at = $now
                """,
                rows=[{"canonical_id": a["canonical_id"],
                       "community_id": a["community_id"]} for a in assignments],
                now=now,
            )
        log.info("neo4j.communities_written", count=len(communities), members=len(assignments))
        return len(communities)

    def link_regulation_applicability(self, code: str, entity_classes: list[str]) -> None:
        cypher = """
        MATCH (r:Regulation {code: $code})
        UNWIND $classes AS cls
        MERGE (e:Entity {normalized_text: toLower(cls), entity_type: 'REGULATED_ENTITY'})
        ON CREATE SET e.surface_text = cls
        MERGE (r)-[rel:APPLIES_TO]->(e)
        SET rel.updated_at = $now,
            rel.created_at = coalesce(rel.created_at, $now)
        """
        with self._get_driver().session() as session:
            session.run(cypher, code=code, classes=entity_classes, now=now_iso())

    def prune_orphan_entities(self) -> int:
        """Delete Entity nodes with no relationships of any kind.

        These accumulate across re-ingestion: delete_document_graph removes a
        chunk and its MENTIONS_ENTITY edges, but Entity nodes are global
        (keyed by canonical_id, shared across documents), so an entity whose
        last referencing chunk was deleted — and not re-linked on reprocess —
        is left dangling. Such a node has no MENTIONS_ENTITY, REQUIRES,
        CO_OCCURS_WITH, or BELONGS_TO edge and contributes nothing to
        retrieval or analytics, so it's safe to remove.

        Returns the number of entities pruned.
        """
        cypher = """
        MATCH (e:Entity)
        WHERE NOT (e)--()
        WITH e LIMIT 50000
        DETACH DELETE e
        RETURN count(e) AS pruned
        """
        total = 0
        with self._get_driver().session() as session:
            # Batch in case of a very large orphan set (avoids a huge tx).
            while True:
                pruned = session.run(cypher).single()["pruned"]
                total += pruned
                if pruned == 0:
                    break
        log.info("neo4j.orphan_entities_pruned", count=total)
        return total

    def delete_document_graph(self, chunk_node_ids: list[str]) -> None:
        if not chunk_node_ids:
            return
        with self._get_driver().session() as session:
            session.run(
                "UNWIND $ids AS id MATCH (c:Chunk {node_id: id}) DETACH DELETE c",
                ids=chunk_node_ids,
            )

    # ------------------------------------------------------------ readers
    def regulation_context(self, regulation_codes: list[str]) -> list[dict]:
        """Graph leg of hybrid retrieval: regulation properties + its most
        salient obligations, traversing via the Document layer so high-degree
        Regulation nodes are not scanned for every chunk directly.

        Obligations are ranked by how often the entity is mentioned across the
        regulation's documents (mention_count) so the most characteristic terms
        for that regulation surface first, rather than an arbitrary slice of
        every DIRECTIVE/METRIC/FRAMEWORK that happens to co-appear. This keeps a
        KYC query's context KYC-centric instead of pulling in incidental CRAR/
        SLR/CRR mentions.
        """
        cypher = """
        MATCH (r:Regulation) WHERE r.code IN $codes
        OPTIONAL MATCH (r)-[:REGULATES]->(d:Document)-[:CONTAINS]->(c:Chunk)
        OPTIONAL MATCH (c)-[m:MENTIONS_ENTITY]->(e:Entity)
        WHERE e.entity_type IN ['DIRECTIVE', 'FINANCIAL_METRIC', 'FRAMEWORK']
        WITH r, e,
             count(DISTINCT c) AS mention_count,
             max(m.confidence_score) AS confidence
        WHERE e IS NOT NULL
        WITH r, e, mention_count, confidence
        ORDER BY mention_count DESC, confidence DESC
        WITH r, collect({text: e.surface_text, confidence: confidence,
                         mentions: mention_count})[..12] AS obligations
        RETURN r.code AS code, r.title AS title, obligations
        """
        with self._get_driver().session() as session:
            return [dict(rec) for rec in session.run(cypher, codes=regulation_codes)]

    def chunks_for_entities(self, canonical_names: list[str], limit: int = 20) -> list[dict]:
        """Returns matching chunks ordered by mention confidence, with the
        owning Document's filename for provenance. Matches on the resolved
        canonical_name (or any recorded surface form) so queries for an alias
        ("RBI") hit the canonical entity ("Reserve Bank of India")."""
        cypher = """
        MATCH (c:Chunk)-[m:MENTIONS_ENTITY]->(e:Entity)
        WHERE e.canonical_name IN $names
           OR any(sf IN coalesce(e.surface_forms, []) WHERE sf IN $names)
        OPTIONAL MATCH (d:Document)-[:CONTAINS]->(c)
        RETURN DISTINCT c.node_id AS node_id, c.name AS name, c.text AS text,
                        c.qdrant_id AS qdrant_id,
                        coalesce(d.filename, c.filename) AS filename,
                        c.page_numbers AS page_numbers,
                        max(m.confidence_score) AS confidence
        ORDER BY confidence DESC
        LIMIT $limit
        """
        with self._get_driver().session() as session:
            return [dict(rec) for rec in session.run(cypher, names=canonical_names, limit=limit)]

    def active_documents(self, as_of: str | None = None) -> list[dict]:
        """Point-in-time document view (KG review §9). With ``as_of`` (ISO
        date/datetime string) returns the documents in force at that instant;
        without it, returns all currently-active documents (valid_to IS NULL)."""
        if as_of is None:
            cypher = """
            MATCH (d:Document) WHERE d.valid_to IS NULL
            RETURN d.document_id AS document_id, d.filename AS filename,
                   d.version AS version, d.valid_from AS valid_from
            ORDER BY d.filename
            """
            params: dict = {}
        else:
            cypher = """
            MATCH (d:Document)
            WHERE d.valid_from <= $as_of
              AND (d.valid_to IS NULL OR d.valid_to > $as_of)
            RETURN d.document_id AS document_id, d.filename AS filename,
                   d.version AS version, d.valid_from AS valid_from
            ORDER BY d.filename
            """
            params = {"as_of": as_of}
        with self._get_driver().session() as session:
            return [dict(rec) for rec in session.run(cypher, **params)]

    def graph_stats(self) -> dict:
        """Lightweight health/quality snapshot (KG review §11, §12).

        Reports node/relationship counts by label/type plus data-quality
        signals: orphan chunks (no parent Document via CONTAINS), isolated
        entities (no edges), and supernodes (degree > 100) — all indicate
        extraction or modelling problems rather than genuine structure for a
        heavily cross-referential corpus.
        """
        stats: dict = {}
        with self._get_driver().session() as session:
            stats["nodes_by_label"] = {
                rec["label"]: rec["c"]
                for rec in session.run(
                    "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c ORDER BY c DESC"
                )
            }
            stats["rels_by_type"] = {
                rec["t"]: rec["c"]
                for rec in session.run(
                    "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
                )
            }
            stats["orphan_chunks"] = session.run(
                "MATCH (c:Chunk) WHERE NOT (:Document)-[:CONTAINS]->(c) RETURN count(c) AS c"
            ).single()["c"]
            stats["isolated_entities"] = session.run(
                "MATCH (e:Entity) WHERE NOT (:Chunk)-[:MENTIONS_ENTITY]->(e) "
                "AND NOT ()-[:REQUIRES]->(e) AND NOT (e)-[:REQUIRES]->() RETURN count(e) AS c"
            ).single()["c"]
            stats["supernodes"] = [
                {"name": rec["name"], "type": rec["type"], "degree": rec["deg"]}
                for rec in session.run(
                    "MATCH (e:Entity)-[r]-() WITH e, count(r) AS deg WHERE deg > 100 "
                    "RETURN e.canonical_name AS name, e.entity_type AS type, deg "
                    "ORDER BY deg DESC LIMIT 20"
                )
            ]
        return stats

    # ----------------------------------------------------------- internals
    def _run_with_apoc_fallback(self, cypher: str, **params) -> None:
        """Plain UNWIND+MERGE first; on constraint/lock errors retry row-by-row
        via apoc.periodic so one bad row can't fail the whole batch."""
        try:
            with self._get_driver().session() as session:
                session.run(cypher, **params)
        except Exception as exc:
            log.warning("neo4j.batch_failed_retrying_rowwise", error=str(exc)[:200])
            rows = params.get("rows", [])
            with self._get_driver().session() as session:
                for row in rows:
                    try:
                        session.run(cypher, rows=[row])
                    except Exception as row_exc:
                        log.error("neo4j.row_failed", error=str(row_exc)[:200])

    def close(self) -> None:
        if GraphBuilder._driver is not None:
            GraphBuilder._driver.close()
            # Reset so the next _get_driver() rebuilds a live driver. Without
            # this, the closed driver object lingers as a non-None singleton
            # and every later session() raises "Driver closed" — which broke
            # the graph retrieval leg after the startup schema bootstrap called
            # close() on the shared driver.
            GraphBuilder._driver = None


def chunk_display_name(section_title: str | None, page_numbers: list[int] | None, chunk_index: int) -> str:
    """Human-readable Neo4j node name — never a raw UUID."""
    pages = page_numbers or []
    page_part = f"p. {pages[0]}" if len(pages) == 1 else (f"pp. {pages[0]}–{pages[-1]}" if pages else "")
    title = (section_title or f"Chunk {chunk_index + 1}").strip()
    return f"{title} ({page_part})" if page_part else title