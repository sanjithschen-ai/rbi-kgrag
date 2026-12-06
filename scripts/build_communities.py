#!/usr/bin/env python
"""Build the Topic Community layer over the entity co-occurrence graph.

Run AFTER ingestion (communities are a global computation over all entities,
so they can't be built per-document). Re-run whenever the corpus grows
materially.

    python scripts/build_communities.py
    python scripts/build_communities.py --min-edge-count 2 --min-size 3

This connects to Neo4j directly via the same settings the app uses, runs
Louvain in-process (networkx + python-louvain), and writes
(:Entity)-[:BELONGS_TO]->(:TopicCommunity) edges.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect & write topic communities")
    parser.add_argument("--min-edge-count", type=int, default=1,
                        help="ignore co-occurrence edges seen fewer than N times")
    parser.add_argument("--min-size", type=int, default=2,
                        help="drop communities smaller than N entities")
    parser.add_argument("--seed", type=int, default=42, help="random seed (reproducibility)")
    parser.add_argument("--no-prune", action="store_true",
                        help="skip pruning dangling Entity nodes (no edges) before detection")
    args = parser.parse_args()

    # Imported here so --help works even if heavy deps aren't installed yet.
    from app.services.community_service import detect_communities

    try:
        summary = detect_communities(
            min_edge_count=args.min_edge_count,
            min_community_size=args.min_size,
            random_state=args.seed,
            prune_orphans=not args.no_prune,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] community detection failed: {exc}")
        sys.exit(1)

    print("Topic communities built:")
    if summary.get("orphans_pruned"):
        print(f"  orphan entities pruned  {summary['orphans_pruned']}")
    print(f"  communities        {summary['communities']}")
    print(f"  entities assigned  {summary['entities_assigned']}")
    print(f"  co-occ edges used  {summary['edges']}")
    if "modularity" in summary:
        print(f"  modularity         {summary['modularity']}  (higher = cleaner clusters)")
    if summary["communities"] == 0:
        print("\nNo communities formed. Ingest documents first, then re-run.")
    else:
        print("\nExplore in Neo4j:")
        print("  MATCH (e:Entity)-[:BELONGS_TO]->(tc:TopicCommunity)")
        print("  RETURN tc, e LIMIT 100")


if __name__ == "__main__":
    main()