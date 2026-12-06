rr"""Topic Community detection over the entity co-occurrence graph.

Implements the third layer of the target architecture:

    Entities --belongs_to--> Topic Communities

Communities are dense clusters of entities that frequently co-occur — e.g.
all KYC/CDD/AML entities tend to cluster, capital-adequacy entities form
another cluster, etc. This is a *global* computation over the whole entity
graph, so it runs as a batch job after ingestion (scripts/build_communities.py
or the rebuild_communities_task Celery task), not per-document.

Algorithm: Louvain modularity maximisation (python-louvain). It's fast,
deterministic given a fixed random_state, needs no Neo4j GDS plugin, and
handles our scale (tens of thousands of entities) comfortably in-process.

Each community gets ``top_terms`` — the highest-degree member entities within
the community — which become the human-readable community label in Neo4j
("Topic 3: Know Your Customer, Customer Due Diligence, ...").
"""
from __future__ import annotations

import structlog

from app.services.graph_builder import GraphBuilder

log = structlog.get_logger(__name__)


def detect_communities(
    min_edge_count: int = 1,
    min_community_size: int = 2,
    random_state: int = 42,
    prune_orphans: bool = True,
) -> dict:
    """Run Louvain over the CO_OCCURS_WITH graph and write the Topic Community
    layer back to Neo4j. Returns a summary dict.

    Args:
        min_edge_count: ignore co-occurrence edges seen fewer than this many
            times (filters incidental one-off co-mentions / noise).
        min_community_size: drop communities smaller than this (singletons and
            pairs rarely represent a meaningful topic).
        random_state: seed for reproducible community assignments.
        prune_orphans: first delete dangling Entity nodes (no edges at all),
            which accumulate across re-ingestion. On by default — this is the
            natural global-maintenance pass to do it in.
    """
    import networkx as nx

    try:
        import community as community_louvain  # python-louvain
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "python-louvain not installed; add 'python-louvain>=0.16' to requirements"
        ) from exc

    gb = GraphBuilder()
    pruned = gb.prune_orphan_entities() if prune_orphans else 0
    edges = gb.fetch_cooccurrence_edges(min_count=min_edge_count)
    if not edges:
        log.warning("communities.no_edges", hint="ingest documents first")
        return {"communities": 0, "entities_assigned": 0, "edges": 0, "orphans_pruned": pruned}

    graph = nx.Graph()
    for e in edges:
        graph.add_edge(e["source"], e["target"], weight=float(e["weight"]))

    partition = community_louvain.best_partition(
        graph, weight="weight", random_state=random_state
    )

    # Group members by community and compute top terms (highest degree).
    degrees = dict(graph.degree(weight="weight"))
    members: dict[int, list[str]] = {}
    for node, comm in partition.items():
        members.setdefault(comm, []).append(node)

    # Re-index communities to contiguous ids, drop tiny ones.
    assignments: list[dict] = []
    kept = 0
    for _, nodes in sorted(members.items(), key=lambda kv: -len(kv[1])):
        if len(nodes) < min_community_size:
            continue
        new_id = kept
        kept += 1
        top = sorted(nodes, key=lambda n: degrees.get(n, 0), reverse=True)[:5]
        # canonical_id is "{type}:{slug}"; show the slug portion as the term
        top_terms = [t.split(":", 1)[-1].replace("_", " ") for t in top]
        for n in nodes:
            assignments.append({
                "canonical_id": n,
                "community_id": new_id,
                "size": len(nodes),
                "top_terms": top_terms,
            })

    count = gb.write_communities(assignments, algorithm="louvain")
    summary = {
        "communities": count,
        "entities_assigned": len(assignments),
        "edges": len(edges),
        "modularity": round(community_louvain.modularity(partition, graph, weight="weight"), 4),
        "orphans_pruned": pruned,
    }
    log.info("communities.done", **summary)
    return summary