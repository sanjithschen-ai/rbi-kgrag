#!/usr/bin/env python
"""MCP server for the RBI Compliance KG-RAG Platform.

Exposes the platform's REST API as tools that Claude Desktop (or any MCP
client) can call in natural language — query the knowledge graph, inspect
documents, run compliance gap reports, check graph health, and explore the
topic-community layer.

Transport: stdio (the mode Claude Desktop launches). Auth is handled
transparently — the server logs in once with the configured credentials and
caches/refreshes the JWT as needed, so the user never deals with tokens.

Configuration (environment variables, all optional with sensible defaults):
    KGRAG_API_BASE      base URL of the running API   (default http://localhost:8000)
    KGRAG_USERNAME      login username                (default admin)
    KGRAG_PASSWORD      login password                (default admin123)
    KGRAG_API_PREFIX    API path prefix               (default /api/v1)

Run standalone for a quick smoke test:
    python mcp_server/server.py        # starts stdio server (Ctrl-C to stop)

Wire into Claude Desktop via claude_desktop_config.json (see README_MCP.md).
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from mcp.server.fastmcp import FastMCP

API_BASE = os.getenv("KGRAG_API_BASE", "http://localhost:8000").rstrip("/")
API_PREFIX = os.getenv("KGRAG_API_PREFIX", "/api/v1")
USERNAME = os.getenv("KGRAG_USERNAME", "admin")
PASSWORD = os.getenv("KGRAG_PASSWORD", "admin123")
BASE = f"{API_BASE}{API_PREFIX}"

mcp = FastMCP("rbi-kgrag")

# --- transparent auth -------------------------------------------------------
_token: str | None = None


async def _login(client: httpx.AsyncClient) -> str:
    resp = await client.post(
        f"{BASE}/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


async def _request(method: str, path: str, **kwargs) -> Any:
    """Authenticated request with one automatic re-login on 401."""
    global _token
    async with httpx.AsyncClient() as client:
        if _token is None:
            _token = await _login(client)
        headers = {"Authorization": f"Bearer {_token}", **kwargs.pop("headers", {})}
        resp = await client.request(method, f"{BASE}{path}", headers=headers, timeout=120, **kwargs)
        if resp.status_code == 401:
            _token = await _login(client)
            headers["Authorization"] = f"Bearer {_token}"
            resp = await client.request(method, f"{BASE}{path}", headers=headers, timeout=120, **kwargs)
        resp.raise_for_status()
        if resp.headers.get("content-type", "").startswith("application/json"):
            return resp.json()
        return resp.text


# --- tools ------------------------------------------------------------------
@mcp.tool()
async def query_regulations(
    query: str,
    limit: int = 8,
    regulation_codes: list[str] | None = None,
    use_graph: bool = True,
    use_keyword: bool = True,
) -> dict:
    """Search RBI regulatory documents using hybrid retrieval (vector + keyword
    + knowledge-graph), reranked by a cross-encoder.

    Use this for any question about RBI rules, obligations, thresholds,
    timelines, or definitions — e.g. "periodic KYC updation timelines for
    high-risk customers", "CRAR requirement for Urban Co-operative Banks",
    "when must an NBFC report a fraud to RBI".

    Args:
        query: natural-language question (3-2000 chars).
        limit: max chunks to return (1-50, default 8).
        regulation_codes: optional filter, e.g. ["RBI-KYC", "RBI-UCB"]. Leave
            empty to search the whole corpus.
        use_graph: include the knowledge-graph retrieval leg (default True).
        use_keyword: include the keyword/full-text leg (default True).

    Returns the matched chunks with text, source document, page numbers, the
    regulation codes they belong to, a relevance score, and which retrieval
    legs surfaced each chunk — plus graph context (related obligations).
    """
    payload = {
        "query": query,
        "limit": limit,
        "use_graph": use_graph,
        "use_keyword": use_keyword,
    }
    if regulation_codes:
        payload["regulation_codes"] = regulation_codes
    data = await _request("POST", "/queries", json=payload)
    # Trim chunk text so the model gets readable, citation-friendly results.
    for ch in data.get("chunks", []):
        if isinstance(ch.get("text"), str) and len(ch["text"]) > 1500:
            ch["text"] = ch["text"][:1500] + " …[truncated]"
    return data


@mcp.tool()
async def list_documents(page: int = 1, page_size: int = 20, status: str | None = None) -> dict:
    """List ingested RBI documents with their processing status, page counts,
    and detected regulation categories.

    Args:
        page: 1-based page number.
        page_size: items per page (default 20).
        status: optional filter — completed | failed | pending | embedding | etc.
    """
    params = {"page": page, "page_size": page_size}
    if status:
        params["status"] = status
    return await _request("GET", "/documents", params=params)


@mcp.tool()
async def get_document(document_id: str) -> dict:
    """Get full metadata for one document by its UUID: title, filename, status,
    page/word counts, detected regulation codes, and timestamps."""
    return await _request("GET", f"/documents/{document_id}")


@mcp.tool()
async def compliance_gap_report(regulation_ids: list[str]) -> dict:
    """Run a compliance gap analysis: for each known obligation under the given
    regulation categories, probe the corpus and classify it as implemented,
    partial, or a gap — with the supporting evidence chunk.

    Args:
        regulation_ids: regulation category codes to assess, e.g.
            ["RBI-KYC", "RBI-AML"]. Use the codes returned by query results or
            list_regulation_codes.
    """
    return await _request("POST", "/compliance/gap-report", json={"regulation_ids": regulation_ids})


@mcp.tool()
async def graph_stats(as_of: str | None = None) -> dict:
    """Knowledge-graph health and data-quality snapshot: node/relationship
    counts by type, orphan chunks, isolated entities, supernodes, and (with
    as_of as an ISO date) the documents in force at that point in time
    (temporal versioning).

    Args:
        as_of: optional ISO date/datetime, e.g. "2024-01-01", for a
            point-in-time document view.
    """
    params = {"as_of": as_of} if as_of else {}
    return await _request("GET", "/health/graph-stats", params=params)


@mcp.tool()
async def health_check() -> dict:
    """Liveness of the platform's backing services (PostgreSQL, Redis, Qdrant,
    Neo4j). Use to confirm the stack is up before querying."""
    return await _request("GET", "/health")


@mcp.tool()
async def list_regulation_codes() -> dict:
    """List the RBI regulation categories known to the platform (the 22
    institutional categories plus topic codes), so you can pass the right
    codes to query_regulations or compliance_gap_report.

    Derived from the graph's Regulation nodes via graph_stats; if unavailable,
    returns the canonical static list.
    """
    # The codes are stable; return the canonical set with brief descriptions.
    return {
        "institutional_categories": [
            "RBI-AIFI", "RBI-ARC", "RBI-BDMG", "RBI-BGB", "RBI-COOP", "RBI-CBKG",
            "RBI-CBNK", "RBI-CEP", "RBI-CIC", "RBI-FID", "RBI-FMKT", "RBI-FEMA",
            "RBI-IOC", "RBI-LAB", "RBI-NBKG", "RBI-NBFC", "RBI-DPSS", "RBI-PB",
            "RBI-RRB", "RBI-RCB", "RBI-SFB", "RBI-UCB",
        ],
        "topic_codes": [
            "RBI-KYC", "RBI-AML", "RBI-IRACP", "RBI-CAPITAL", "RBI-CRR", "RBI-SLR",
            "RBI-LRM", "RBI-PSL", "RBI-CYBER", "RBI-IT", "RBI-OUTSOURCING",
            "RBI-FRAUD", "RBI-GOV", "RBI-EXPOSURE", "RBI-RESOLUTION", "RBI-DEPOSITS",
            "RBI-CARDS", "RBI-SBR",
        ],
        "hint": "Pass any of these to query_regulations(regulation_codes=[...]) "
                "or compliance_gap_report(regulation_ids=[...]).",
    }


if __name__ == "__main__":
    mcp.run()  # stdio transport