"""Unit tests for the v2 graph layer (Document node, provenance, confidence,
relationship folding) and the entity_extractor reclassification changes.

The Neo4j driver itself is mocked — these tests assert on (a) the Cypher
text shape and parameter rows passed to session.run, and (b) the
data-shaping logic in document_service / entity_extractor that feeds it.
A live Neo4j instance is exercised manually (see README) since this sandbox
has no network access to the Neo4j distribution.
"""
from unittest.mock import MagicMock

from app.services.entity_extractor import EntityExtractor, ObligationTriple
from app.services.graph_builder import NODE_SUPPRESSED_ENTITY_TYPES, GraphBuilder


def make_builder_with_mock_driver():
    gb = GraphBuilder()
    mock_session = MagicMock()
    mock_session.__enter__ = MagicMock(return_value=mock_session)
    mock_session.__exit__ = MagicMock(return_value=False)
    mock_driver = MagicMock()
    mock_driver.session.return_value = mock_session
    GraphBuilder._driver = mock_driver
    return gb, mock_session


def teardown_module(module):
    GraphBuilder._driver = None


def test_ensure_schema_includes_document_constraint():
    gb, session = make_builder_with_mock_driver()
    gb.ensure_schema()
    statements = [call.args[0] for call in session.run.call_args_list]
    assert any("unique_document_id" in s for s in statements)
    assert any("FOR (d:Document)" in s for s in statements)
    assert any("document_checksum" in s for s in statements)
    assert any("unique_entity_canonical_id" in s for s in statements)


def test_upsert_document_links_regulations():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_document({
        "document_id": "doc-123",
        "filename": "master_direction_ucb.pdf",
        "checksum_sha256": "abc123",
        "doc_type": "pdf_native",
        "title": "Master Direction - UCB",
        "regulation_codes": ["RBI-UCB", "RBI-KYC"],
    })
    cypher, kwargs = session.run.call_args.args[0], session.run.call_args.kwargs
    assert "MERGE (d:Document {document_id: $document_id})" in cypher
    assert "MERGE (r)-[rel:REGULATES]->(d)" in cypher
    assert kwargs["document_id"] == "doc-123"
    assert kwargs["regulation_codes"] == ["RBI-UCB", "RBI-KYC"]


def test_upsert_chunks_links_to_document_via_contains():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_chunks([{
        "node_id": "doc-123::chunk_0",
        "name": "Section 1 (p. 1)",
        "text": "some text",
        "qdrant_id": "qpt-1",
        "page_numbers": [1],
        "section": "Section 1",
        "regulation_codes": ["RBI-UCB"],
        "filename": "md_ucb.pdf",
        "document_id": "doc-123",
        "chunk_index": 0,
    }])
    cypher = session.run.call_args.args[0]
    assert "MERGE (d)-[cont:CONTAINS]->(c)" in cypher
    assert "GOVERNED_BY" in cypher
    rows = session.run.call_args.kwargs["rows"]
    assert rows[0]["document_id"] == "doc-123"
    assert "now" in rows[0]


def test_upsert_entities_filters_suppressed_types():
    gb, session = make_builder_with_mock_driver()
    entities = [
        {"chunk_node_id": "c1", "surface_text": "90", "normalized_text": "90",
         "entity_type": "CARDINAL", "confidence": 0.75,
         "canonical_id": "CARDINAL:90", "canonical_name": "90"},
        {"chunk_node_id": "c1", "surface_text": "KYC", "normalized_text": "kyc",
         "entity_type": "DIRECTIVE", "confidence": 0.95,
         "canonical_id": "DIRECTIVE:know_your_customer", "canonical_name": "Know Your Customer"},
    ]
    gb.upsert_entities(entities)
    rows = session.run.call_args.kwargs["rows"]
    assert len(rows) == 1
    assert rows[0]["entity_type"] == "DIRECTIVE"
    cypher = session.run.call_args.args[0]
    assert "MERGE (e:Entity {canonical_id: row.canonical_id})" in cypher
    assert "MENTIONS_ENTITY" in cypher
    assert "occurrence_count" in cypher
    assert "surface_forms" in cypher


def test_upsert_entities_all_suppressed_skips_call():
    gb, session = make_builder_with_mock_driver()
    entities = [
        {"chunk_node_id": "c1", "surface_text": "12 January 2024", "normalized_text": "12 january 2024",
         "entity_type": "DATE", "confidence": 0.9,
         "canonical_id": "DATE:12_january_2024", "canonical_name": "12 January 2024"},
    ]
    gb.upsert_entities(entities)
    session.run.assert_not_called()


def test_node_suppressed_types_cover_review_recommendations():
    # KG review §1: CARDINAL/MONEY/DATE/etc should never become nodes
    assert "CARDINAL" in NODE_SUPPRESSED_ENTITY_TYPES
    assert "MONETARY_AMOUNT" in NODE_SUPPRESSED_ENTITY_TYPES
    assert "DATE" in NODE_SUPPRESSED_ENTITY_TYPES
    # but ROLE (reclassified PERSON) and ORGANIZATION must NOT be suppressed
    assert "ROLE" not in NODE_SUPPRESSED_ENTITY_TYPES
    assert "ORGANIZATION" not in NODE_SUPPRESSED_ENTITY_TYPES


def test_upsert_obligation_triples_carries_provenance_and_folding():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_obligation_triples([{
        "subject": "Urban Co-operative Bank",
        "subject_canonical_id": "OBLIGATION_PARTY:urban_co_operative_bank",
        "subject_canonical_name": "Urban Co-operative Bank",
        "subject_normalized": "urban co-operative bank",
        "predicate": "SHALL",
        "obj": "Customer Due Diligence",
        "object_canonical_id": "OBLIGATION_TARGET:customer_due_diligence",
        "object_canonical_name": "Customer Due Diligence",
        "object_normalized": "customer due diligence",
        "sentence": "UCBs shall conduct customer due diligence.",
        "confidence": 0.85,
        "source_document": "md_ucb.pdf",
        "source_chunk_id": "doc-123::chunk_3",
        "extraction_method": "dependency_parse_obligation_verb",
    }])
    cypher = session.run.call_args.args[0]
    assert "MERGE (s)-[rel:REQUIRES]->(o)" in cypher
    assert "MERGE (s:Entity {canonical_id: row.subject_canonical_id})" in cypher
    assert "occurrence_count" in cypher
    rows = session.run.call_args.kwargs["rows"]
    assert rows[0]["source_document"] == "md_ucb.pdf"
    assert rows[0]["confidence"] == 0.85
    assert rows[0]["subject_canonical_id"] == "OBLIGATION_PARTY:urban_co_operative_bank"


def test_obligation_triple_defensive_fallback_when_unresolved():
    """If a caller passes a bare triple without canonical fields, the builder
    must synthesize them rather than emitting a null MERGE key."""
    gb, session = make_builder_with_mock_driver()
    gb.upsert_obligation_triples([{
        "subject": "Bank", "predicate": "SHALL", "obj": "report",
        "sentence": "Bank shall report.",
    }])
    rows = session.run.call_args.kwargs["rows"]
    assert rows[0]["subject_canonical_id"] == "OBLIGATION_PARTY:bank"
    assert rows[0]["object_canonical_id"] == "OBLIGATION_TARGET:report"


def test_regulation_context_traverses_document_layer():
    gb, session = make_builder_with_mock_driver()
    session.run.return_value = []
    gb.regulation_context(["RBI-UCB"])
    cypher = session.run.call_args.args[0]
    assert "REGULATES" in cypher
    assert "CONTAINS" in cypher
    assert "MENTIONS_ENTITY" in cypher


# --------------------------------------------------------------------------
# entity_extractor: PERSON -> ROLE reclassification, obligation confidence
# --------------------------------------------------------------------------

def test_person_reclassified_to_role():
    assert EntityExtractor._map_spacy_label("PERSON") == "ROLE"
    assert EntityExtractor._map_spacy_label("ORG") == "ORGANIZATION"
    assert EntityExtractor._map_spacy_label("GPE") == "LOCATION"


def test_obligation_triple_has_confidence_field():
    t = ObligationTriple(
        subject="Bank", predicate="SHALL", obj="report",
        sentence="Bank shall report.", directionality="subject_of_obligation",
    )
    assert 0.0 <= t.confidence <= 1.0
    assert t.confidence == 0.6  # default


# --------------------------------------------------------------------------
# Temporal versioning (#7 / KG review §9)
# --------------------------------------------------------------------------

def test_upsert_document_sets_temporal_fields():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_document({
        "document_id": "doc-v2",
        "filename": "md_kyc.pdf",
        "checksum_sha256": "new-sum",
        "doc_type": "pdf_native",
        "title": "KYC MD v2",
        "regulation_codes": ["RBI-KYC"],
        "supersedes_document_id": "doc-v1",
    })
    cypher = session.run.call_args.args[0]
    assert "d.valid_from" in cypher
    assert "d.valid_to = null" in cypher
    assert "SUPERSEDES" in cypher
    kwargs = session.run.call_args.kwargs
    assert kwargs["supersedes_document_id"] == "doc-v1"


def test_upsert_document_without_supersession():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_document({
        "document_id": "doc-1", "filename": "f.pdf", "checksum_sha256": "s",
        "doc_type": "pdf_native", "title": "t", "regulation_codes": [],
    })
    # supersedes is None -> the FOREACH guard yields no SUPERSEDES write
    assert session.run.call_args.kwargs["supersedes_document_id"] is None


def test_active_documents_query_shapes():
    gb, session = make_builder_with_mock_driver()
    session.run.return_value = []
    gb.active_documents()  # no as_of
    assert "d.valid_to IS NULL" in session.run.call_args.args[0]
    gb.active_documents("2023-01-01")
    cypher = session.run.call_args.args[0]
    assert "d.valid_from <= $as_of" in cypher
    assert session.run.call_args.kwargs["as_of"] == "2023-01-01"


def test_schema_includes_temporal_and_quality_indexes():
    gb, session = make_builder_with_mock_driver()
    gb.ensure_schema()
    stmts = [c.args[0] for c in session.run.call_args_list]
    assert any("document_valid_to" in s for s in stmts)
    assert any("document_version" in s for s in stmts)
    assert any("entity_canonical_name" in s for s in stmts)
    assert any("chunk_qdrant_id" in s for s in stmts)