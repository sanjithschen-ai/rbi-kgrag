"""Tests for VectorStore.search — specifically the qdrant-client API migration
from the removed .search() to .query_points() (with a legacy fallback).
Motivated by a production 500: 'QdrantClient' object has no attribute 'search'.
"""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("qdrant_client")  # search() imports qdrant_client.models

from app.services.vector_store import VectorStore


def _hit(score, payload):
    return SimpleNamespace(score=score, payload=payload)


def _store_with_client(client):
    vs = VectorStore()
    vs._get_client = lambda: client          # type: ignore[method-assign]
    vs.ensure_collection = lambda: None       # type: ignore[method-assign]
    return vs


def test_search_uses_query_points_when_available():
    client = MagicMock()
    # modern client: has query_points, returns response with .points
    client.query_points.return_value = SimpleNamespace(
        points=[_hit(0.9, {"chunk_id": "c1"}), _hit(0.8, {"chunk_id": "c2"})]
    )
    # ensure the legacy path is NOT taken
    del client.search
    vs = _store_with_client(client)

    out = vs.search([0.1, 0.2, 0.3], limit=2)
    assert client.query_points.called
    assert out[0]["score"] == 0.9
    assert out[0]["chunk_id"] == "c1"
    assert len(out) == 2


def test_search_falls_back_to_legacy_search():
    # legacy client: no query_points attribute, has .search
    class LegacyClient:
        def __init__(self):
            self.searched = False

        def search(self, **kwargs):
            self.searched = True
            return [_hit(0.7, {"chunk_id": "old"})]

    client = LegacyClient()
    vs = _store_with_client(client)

    out = vs.search([0.1, 0.2], limit=1)
    assert client.searched
    assert out[0]["chunk_id"] == "old"


def test_search_passes_regulation_filter():
    client = MagicMock()
    client.query_points.return_value = SimpleNamespace(points=[])
    del client.search
    vs = _store_with_client(client)

    vs.search([0.1], limit=5, regulation_codes=["RBI-KYC"])
    # a filter object should have been passed to query_points
    _, kwargs = client.query_points.call_args
    assert kwargs["query_filter"] is not None
    assert kwargs["limit"] == 5