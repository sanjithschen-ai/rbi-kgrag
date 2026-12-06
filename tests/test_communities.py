"""Tests for the entity relationship layer (CO_OCCURS_WITH) and the topic
community layer (BELONGS_TO -> TopicCommunity)."""
from unittest.mock import MagicMock

import pytest

from app.services.graph_builder import GraphBuilder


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


# --------------------------------------------------------------------------
# Co-occurrence (Entities --connected_by--> Relationships)
# --------------------------------------------------------------------------

def test_cooccurrence_orders_pair_deterministically():
    gb, session = make_builder_with_mock_driver()
    # Pass the pair in both orders; both must normalize to the same (lo, hi)
    gb.upsert_cooccurrences([
        {"a_canonical_id": "ORG:zeta", "b_canonical_id": "ORG:alpha", "chunk_node_id": "c1"},
    ])
    rows = session.run.call_args.kwargs["rows"]
    assert rows[0]["lo"] == "ORG:alpha"
    assert rows[0]["hi"] == "ORG:zeta"
    cypher = session.run.call_args.args[0]
    assert "MERGE (a)-[rel:CO_OCCURS_WITH]->(b)" in cypher
    assert "rel.count" in cypher
    assert "source_chunks" in cypher


def test_cooccurrence_skips_self_pairs():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_cooccurrences([
        {"a_canonical_id": "ORG:x", "b_canonical_id": "ORG:x", "chunk_node_id": "c1"},
    ])
    # Only self-pair given -> nothing to write
    session.run.assert_not_called()


def test_cooccurrence_empty_noop():
    gb, session = make_builder_with_mock_driver()
    gb.upsert_cooccurrences([])
    session.run.assert_not_called()


def test_fetch_cooccurrence_edges_query_shape():
    gb, session = make_builder_with_mock_driver()
    session.run.return_value = []
    gb.fetch_cooccurrence_edges(min_count=2)
    cypher = session.run.call_args.args[0]
    assert "CO_OCCURS_WITH" in cypher
    assert "canonical_id AS source" in cypher
    assert session.run.call_args.kwargs["min_count"] == 2


# --------------------------------------------------------------------------
# Community writing (Entities --belongs_to--> TopicCommunity)
# --------------------------------------------------------------------------

def test_write_communities_creates_nodes_and_edges():
    gb, session = make_builder_with_mock_driver()
    assignments = [
        {"canonical_id": "DIRECTIVE:kyc", "community_id": 0, "size": 2,
         "top_terms": ["kyc", "cdd"]},
        {"canonical_id": "DIRECTIVE:cdd", "community_id": 0, "size": 2,
         "top_terms": ["kyc", "cdd"]},
    ]
    n = gb.write_communities(assignments)
    assert n == 1
    # Three run calls: clear, create community nodes, link members
    cyphers = [c.args[0] for c in session.run.call_args_list]
    assert any("DETACH DELETE tc" in c for c in cyphers)
    assert any("MERGE (tc:TopicCommunity {community_id: row.community_id})" in c for c in cyphers)
    assert any("MERGE (e)-[b:BELONGS_TO]->(tc)" in c for c in cyphers)


def test_write_communities_empty_noop():
    gb, session = make_builder_with_mock_driver()
    assert gb.write_communities([]) == 0
    session.run.assert_not_called()


def test_prune_orphan_entities_batches_until_zero():
    gb, session = make_builder_with_mock_driver()
    # First batch prunes 3, second batch prunes 0 -> loop stops, total 3
    rec1, rec2 = MagicMock(), MagicMock()
    rec1.__getitem__ = lambda self, k: 3
    rec2.__getitem__ = lambda self, k: 0
    session.run.return_value.single.side_effect = [rec1, rec2]
    total = gb.prune_orphan_entities()
    assert total == 3
    cypher = session.run.call_args.args[0]
    assert "NOT (e)--()" in cypher
    assert "DETACH DELETE e" in cypher


# --------------------------------------------------------------------------
# Louvain detection (networkx) — end to end with graph_builder mocked
# --------------------------------------------------------------------------

def test_detect_communities_clusters_two_groups(monkeypatch):
    """Two dense clusters connected by a single weak bridge should yield two
    communities."""
    pytest.importorskip("community")
    pytest.importorskip("networkx")
    from app.services import community_service

    # Cluster A: a1-a2-a3 fully connected; Cluster B: b1-b2-b3 fully connected;
    # one weak bridge a1-b1.
    fake_edges = [
        {"source": "T:a1", "target": "T:a2", "weight": 5},
        {"source": "T:a2", "target": "T:a3", "weight": 5},
        {"source": "T:a1", "target": "T:a3", "weight": 5},
        {"source": "T:b1", "target": "T:b2", "weight": 5},
        {"source": "T:b2", "target": "T:b3", "weight": 5},
        {"source": "T:b1", "target": "T:b3", "weight": 5},
        {"source": "T:a1", "target": "T:b1", "weight": 1},
    ]
    captured = {}

    def fake_fetch(self, min_count=1):
        return fake_edges

    def fake_write(self, assignments, algorithm="louvain"):
        captured["assignments"] = assignments
        return len({a["community_id"] for a in assignments})

    monkeypatch.setattr(community_service.GraphBuilder, "fetch_cooccurrence_edges", fake_fetch)
    monkeypatch.setattr(community_service.GraphBuilder, "write_communities", fake_write)
    monkeypatch.setattr(community_service.GraphBuilder, "prune_orphan_entities", lambda self: 0)

    summary = community_service.detect_communities(min_community_size=2)
    assert summary["communities"] == 2
    assert summary["entities_assigned"] == 6
    # a-nodes share a community, b-nodes share a community, and they differ
    comm = {a["canonical_id"]: a["community_id"] for a in captured["assignments"]}
    assert comm["T:a1"] == comm["T:a2"] == comm["T:a3"]
    assert comm["T:b1"] == comm["T:b2"] == comm["T:b3"]
    assert comm["T:a1"] != comm["T:b1"]


def test_detect_communities_no_edges(monkeypatch):
    from app.services import community_service

    monkeypatch.setattr(
        community_service.GraphBuilder, "fetch_cooccurrence_edges",
        lambda self, min_count=1: [],
    )
    summary = community_service.detect_communities(prune_orphans=False)
    assert summary["communities"] == 0
    assert summary["entities_assigned"] == 0