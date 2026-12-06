# RBI Compliance KG-RAG Platform

Production-grade Knowledge-Graph-augmented RAG platform for querying RBI regulatory
documents (Master Directions, Notifications, Circulars) across 22 regulation
categories. Hybrid retrieval combines dense vectors, keyword full-text search, and
a Neo4j knowledge graph, fused and reranked with a cross-encoder.

```
                ┌────────────────────────────────────────────────────┐
                │                   FastAPI backend                  │
                │   /auth  /documents  /queries  /compliance /health │
                └──────┬──────────────────┬──────────────────┬───────┘
                       │                  │                  │
              ┌────────▼──────┐   ┌───────▼───────┐   ┌──────▼──────┐
  ingestion   │  PostgreSQL   │   │    Qdrant     │   │    Neo4j    │
  via Celery  │  docs/chunks/ │   │  BGE-large    │   │  Regulation/│
  GPU worker  │  entities/FTS │   │  1024-d HNSW  │   │  Chunk/     │
              └───────────────┘   └───────────────┘   │  Entity/    │
                       ▲                  ▲           │  Obligation │
                       └───── hybrid retrieval ───────┴──────┬──────┘
                                     │                       │
                              bge-reranker-large  ◄──────────┘
```

## Stack

| Component | Technology |
|---|---|
| API | FastAPI + Uvicorn, JWT auth (access/refresh, Redis revocation) |
| Relational store | PostgreSQL 16 (async SQLAlchemy 2, NullPool, FTS via `websearch_to_tsquery`) |
| Vector store | Qdrant v1.9.1, 1024-d `BAAI/bge-large-en-v1.5` |
| Knowledge graph | Neo4j 5.20 (Regulation / Chunk / Entity / obligation triples) |
| Reranker | `BAAI/bge-reranker-large` cross-encoder |
| NLP | spaCy `en_core_web_lg` + EntityRuler with 60+ RBI domain patterns |
| Queue | Celery + Redis (queues: `ingestion`, `analytics`, `monitoring`), Beat schedules |
| PDF ingestion | PyPDF2 with density-based Tesseract OCR fallback |
| RBI monitoring | requests-first scraper with headless-Selenium fallback, SHA-256 change detection |
| Observability | structlog JSON logs, Prometheus, Grafana, Flower |

## Quickstart

Prerequisites: Docker Desktop with Compose v2. GPU acceleration for the worker
requires an NVIDIA GPU + container toolkit (the stack also runs CPU-only —
embedding is just slower).

```bash
# 1. Build images (first build downloads torch cu128 + spaCy model — be patient)
docker compose build

# 2. Start the full stack
docker compose up -d

# 3. Apply database migrations
docker compose exec backend alembic upgrade head

# 4. Seed the 22 RBI regulation categories (from host)
pip install psycopg2-binary celery redis qdrant-client neo4j   # host-side script deps
python scripts/seed_regulations.py

# 5. Place your corpus inside ./raw_pdfs (containers see it at /data/raw_pdfs):
#
#    raw_pdfs/
#      rbi_master_directions/
#        All India Financial Institutions/  *.pdf
#        Asset Reconstruction Companies/    *.pdf
#        ...                                (22 category folders)
#
#    Then register + queue everything — the folder name becomes each
#    document's institutional category and is propagated to chunk-level
#    retrieval filters:
python scripts/ingest_folder.py --dry-run     # scan and report
python scripts/ingest_folder.py --limit 5     # smoke-test a small batch first
python scripts/ingest_folder.py               # the full corpus

#    (Re-running is safe — documents are deduped by SHA-256. Single uploads
#     also work via POST /api/v1/documents/upload; requeue pending/failed
#     docs anytime with scripts/reprocess_all.py.)

# 6. Watch ingestion
docker logs -f kgrag_worker
python scripts/check_databases.py             # counts across all 4 stores
```

### Service URLs

| Service | URL | Credentials |
|---|---|---|
| API docs (Swagger) | http://localhost:8000/docs | — |
| Flower (Celery) | http://localhost:5555 | — |
| Neo4j Browser | http://localhost:7474 | `neo4j` / `kgrag_neo4j_dev` |
| Qdrant dashboard | http://localhost:6333/dashboard | — |
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3001 | `admin` / `admin` |

### Dev users (replace before any real deployment)

| Username | Password | Roles |
|---|---|---|
| `admin` | `admin123` | admin |
| `compliance_officer` | `compliance123` | compliance, viewer |
| `viewer` | `viewer123` | viewer |

```bash
# Login → query in two curl calls
TOKEN=$(curl -s localhost:8000/api/v1/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username":"admin","password":"admin123"}' | python -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')

curl -s localhost:8000/api/v1/queries \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query":"What are the periodic KYC updation timelines for high risk customers?"}' | python -m json.tool
```

## API surface

| Endpoint | Method | Roles | Purpose |
|---|---|---|---|
| `/api/v1/auth/login` | POST | — | Issue access + refresh token pair |
| `/api/v1/auth/refresh` | POST | — | Rotate refresh token, preserve roles |
| `/api/v1/auth/logout` | POST | any | Revoke current token (Redis blacklist) |
| `/api/v1/documents` | GET | any | Paginated document listing |
| `/api/v1/documents/{id}` | GET | any | Document detail + processing status |
| `/api/v1/documents/upload` | POST | admin, compliance | Upload PDF, dedupe by SHA-256, queue ingestion |
| `/api/v1/documents/{id}/reprocess` | POST | admin, compliance | Re-run the full pipeline for one document |
| `/api/v1/queries` | POST | any | Hybrid retrieval + rerank + graph context |
| `/api/v1/compliance/gap-report` | POST | admin, compliance | Probe corpus against the obligation registry |
| `/api/v1/health` | GET | — | Liveness of Postgres / Redis / Qdrant / Neo4j |

## Knowledge graph schema (v2)

```
(Regulation)-[:REGULATES]->(Document)-[:CONTAINS]->(Chunk)
(Chunk)-[:GOVERNED_BY]->(Regulation)                       # 1-hop convenience
(Chunk)-[:MENTIONS_ENTITY {confidence_score, occurrence_count, ...}]->(Entity)
(Entity)-[:REQUIRES {confidence_score, source_document, ...}]->(Entity)
(Entity)-[:CO_OCCURS_WITH {count, weight, source_chunks}]->(Entity)
(Entity)-[:BELONGS_TO]->(TopicCommunity {name, size, top_terms})
(Regulation)-[:APPLIES_TO]->(Entity)
```

The three-layer entity model:

```
Chunk      --MENTIONS_ENTITY-->  Entity
Entity     --CO_OCCURS_WITH-->   Entity          (relationship layer)
Entity     --BELONGS_TO-->       TopicCommunity  (topic clustering layer)
```

- **Relationship layer (`CO_OCCURS_WITH`)** — two entities mentioned in the
  same chunk are linked; the edge folds across all co-mentions with a `count`
  and the set of `source_chunks`, built during ingestion (capped at 25
  entities/chunk to avoid quadratic blow-up).
- **Topic Community layer (`BELONGS_TO` → `TopicCommunity`)** — Louvain
  community detection (networkx + python-louvain, no Neo4j GDS plugin) over
  the co-occurrence graph clusters entities into topics. This is a *global*
  batch job run after ingestion: `python scripts/build_communities.py`,
  `make communities`, or `POST /api/v1/admin/rebuild-communities`. Each
  `TopicCommunity` is labelled with its highest-degree member terms
  (e.g. "Topic 3: know your customer, customer due diligence").

This is a deliberate redesign from a flat `Chunk -> Entity` graph, following
an internal best-practice review. Key changes:

- **Document layer** — one node per source PDF, inserted between `Regulation`
  and its ~50 `Chunk`s. Collapses the `Regulation` supernode: degree drops
  from O(total chunks in category) to O(documents in category).
- **Noise entities dropped** — `CARDINAL`, raw `MONEY`/`DATE`/`PERCENTAGE`/etc.
  are never created as graph nodes (`NODE_SUPPRESSED_ENTITY_TYPES`); they
  remain queryable as chunk-level metadata in Postgres. spaCy `PERSON` is
  reclassified to `ROLE` (titles like "Chief Compliance Officer", not named
  individuals).
- **Relationship folding + confidence** — `MENTIONS_ENTITY` and `REQUIRES`
  edges are `MERGE`d, not duplicated per occurrence; each carries
  `confidence_score` (running average), `occurrence_count`,
  `source_document`, `source_chunk_id`, `extraction_method`, and
  `created_at`/`updated_at`. This is the primary defense against
  high-frequency entities ("Reserve Bank of India") becoming supernodes as
  the corpus scales toward 333 documents.
- **Entity resolution** — surface-form variants collapse to one canonical
  node. "RBI", "Reserve Bank of India", "the Reserve Bank", "the Bank" all
  resolve to `Entity {canonical_id: "ORGANIZATION:reserve_bank_of_india"}`
  via a three-layer resolver (`entity_resolver.py`): a curated RBI alias
  dictionary, deterministic normalization (article stripping, casing), and a
  gated fuzzy fallback (difflib, threshold 0.92). `canonical_id` is the Neo4j
  MERGE key, so re-ingestion never creates duplicates; every recorded surface
  form is preserved in the node's `surface_forms` array for display/audit.
  Query entities are resolved the same way, so a search for an alias hits the
  canonical node. Too-generic bare nouns ("the company", "committee") are
  dropped rather than creating supernode noise.
- **Confidence-weighted retrieval & RRF fusion** — the three retrieval legs
  (vector / keyword / graph) are fused with Reciprocal Rank Fusion
  (`RRF_K = 60`), which is robust to the legs producing scores on
  incomparable scales. The graph leg's contribution is weighted by
  `MENTIONS_ENTITY.confidence_score`, and chunks surfacing in more than one
  leg get a small consensus bonus, before `bge-reranker-large` reranks the
  fused list (`hybrid_retriever.py`).
- **Temporal versioning** — every `Document` carries `valid_from`/`valid_to`/
  `version`; `valid_to = null` means in force. When a circular is re-ingested
  with a changed checksum under the same filename, the prior version's
  `valid_to` is stamped and a `(:Document)-[:SUPERSEDES]->(:Document)` edge
  records the lineage, so point-in-time compliance queries ("what applied on
  2023-01-01?") stay answerable (`graph_builder.active_documents(as_of)`).
- **Data-quality monitoring** — `GET /api/v1/health/graph-stats` (admin/
  compliance) and `scripts/check_databases.py` report node/relationship
  counts, orphan chunks, isolated entities, and supernodes (degree > 100)
  after each ingestion batch.
- **Obligation triple confidence** — `entity_extractor.py` scores each
  extracted `(subject, verb, object)` triple (0.5 base, +0.2 for a complete
  subject+object, +0.15 if either side resolves via a high-precision pattern
  match) rather than treating all extractions as equally trustworthy.

Explore in Neo4j Browser (http://localhost:7474):

```cypher
// 1-hop from a regulation category: its documents
MATCH (r:Regulation {code: "RBI-UCB"})-[:REGULATES]->(d:Document)
RETURN r, d LIMIT 25

// a document's chunks
MATCH (d:Document {filename: "md_ucb_2025.pdf"})-[:CONTAINS]->(c:Chunk)
RETURN d, c LIMIT 50

// highest-confidence obligations
MATCH (s:Entity)-[r:REQUIRES]->(o:Entity)
RETURN s.surface_text, r.predicate, o.surface_text, r.confidence_score, r.source_document
ORDER BY r.confidence_score DESC LIMIT 20

// entity relationship layer (co-occurrence)
MATCH (a:Entity)-[r:CO_OCCURS_WITH]->(b:Entity)
RETURN a, r, b ORDER BY r.count DESC LIMIT 50

// topic communities and their members
MATCH (e:Entity)-[:BELONGS_TO]->(tc:TopicCommunity)
RETURN tc, e LIMIT 100
```

**Chunk node caption:** `Chunk` nodes carry the chunk id (e.g. `chunk_3`) in
their `name`/`chunk_id` property, which is what Neo4j Browser shows inside the
circle. The readable section/page label is on `section_label`, and the full
hierarchical id on `node_id`. To set the caption explicitly in Browser, click
a `Chunk` node and pick `chunk_id`, or run:
`:style node.Chunk { caption: '{chunk_id}'; }`

## Ingestion pipeline

`pending → extracting → chunking → embedding → indexing_graph → completed | failed`

1. **Extract** — PyPDF2 native text; pages below the character-density threshold are
   OCR'd with Tesseract (via pdf2image/Poppler).
2. **Chunk** — semantic chunking: sentence groups split where adjacent-similarity
   drops below 0.3, bounded 100–2000 tokens, with section-heading detection and
   per-chunk page tracking.
3. **Embed** — BGE-large on GPU (worker) with CPU fallback; stale vectors for the
   document are deleted before upsert.
4. **Graph** — spaCy + EntityRuler extraction (regulation codes, financial metrics,
   directives, organisations), position-based obligation triples
   (`entity —[OBLIGATION]→ object`), MERGEd into Neo4j with human-readable chunk
   display names.

Failures mark the document `failed` with a truncated error on the processing job;
Celery retries with exponential backoff (base 120 s).

## RBI portal monitoring

Celery Beat schedules per source (notifications every 30 min, circulars hourly,
master directions daily at 02:30 IST). Each cycle scrapes the listing page
(requests first, headless Selenium fallback), diffs URL + content SHA-256 against
`rbi_document_index`, downloads at most 25 new PDFs per cycle, registers them, and
queues ingestion automatically.

## Engineering decisions worth knowing

- **Event-loop-safe Celery↔asyncpg** — each task runs in a fresh event loop and the
  async engine is disposed *inside* that loop before it closes, preventing the
  classic "attached to a different loop" failures across tasks.
- **NullPool on Postgres** — connections are never reused across loops/processes;
  correctness over micro-optimisation for this workload.
- **JWT revocation is best-effort by design** — signature + expiry are always
  enforced; the Redis blacklist adds revocation on top and degrades with a loud
  warning rather than turning every request into a 500 during a Redis blip.
- **bcrypt directly, not passlib** — passlib is unmaintained and crashes against
  bcrypt ≥ 4.1.
- **Host scripts use `127.0.0.1`, never `localhost`** — Docker Desktop's IPv6 port
  proxy intermittently refuses connections on Windows; forcing IPv4 (plus
  `connect_timeout=10` and 3 retries) makes the scripts reliable.
- **Two-level regulation taxonomy** — the 22 source folders (Urban Co-operative
  Banks, NBFCs, FEMA, …) are *institutional* categories stamped on every document
  and chunk at ingest; topic codes (KYC, AML, IRACP, …) are *content-detected* per
  chunk. Both live in `regulations_detected`/`regulations_mentioned`, so a single
  retrieval filter answers either "everything applicable to UCBs" or "everything
  about KYC".
- **Keyword-based regulation detection** — real RBI PDFs never contain internal
  codes like `RBI-KYC`, so category detection maps domain keywords (with
  word-boundary matching for short acronyms) to the 22 categories.
- **Lazy heavy imports** — spaCy/torch/Qdrant/Neo4j/Selenium are imported inside
  functions, so the API image stays lean and unit tests run without GPU deps.

## Development

```bash
make help          # all workflows
make test          # 24-test suite: JWT lifecycle, chunker, registry, API gates
make lint          # ruff
make migrate       # alembic upgrade head inside the backend container
make clean         # destroy stack INCLUDING data volumes
```

Tests run fully offline — no datastores needed (`python -m pytest`).

## Production hardening checklist

- [ ] Rotate `JWT_SECRET`, all datastore passwords, and Grafana admin credentials
- [ ] Replace in-memory dev users with your identity provider
- [ ] Restrict `CORS_ORIGINS`
- [ ] Put the API behind TLS (reverse proxy)
- [ ] Pin image digests and enable vulnerability scanning in CI
- [ ] Configure Postgres/Neo4j/Qdrant volume backups