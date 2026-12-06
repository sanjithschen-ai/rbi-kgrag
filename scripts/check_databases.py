#!/usr/bin/env python
"""Print a one-screen status summary of all four datastores.

Usage (from host, stack running):
    python scripts/check_databases.py
"""
from __future__ import annotations

import os

PG_HOST = os.getenv("KGRAG_PG_HOST", "127.0.0.1")  # IPv4 on purpose
PG_PORT = int(os.getenv("KGRAG_PG_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "kgrag_db")
PG_USER = os.getenv("POSTGRES_USER", "kgrag_user")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "kgrag_password_dev")

QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "compliance_chunks")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "kgrag_neo4j_dev")

REDIS_URL = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")


def hr(title: str) -> None:
    print(f"\n{'=' * 12} {title} {'=' * 12}")


def check_postgres() -> None:
    hr("PostgreSQL")
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=PG_HOST, port=PG_PORT, dbname=PG_DB,
            user=PG_USER, password=PG_PASSWORD, connect_timeout=10,
        )
        with conn.cursor() as cur:
            for table in ("documents", "chunks", "extracted_entities",
                          "regulations", "processing_jobs", "rbi_document_index"):
                cur.execute(f"SELECT count(*) FROM {table}")
                print(f"  {table:<22} {cur.fetchone()[0]:>8}")
            cur.execute(
                "SELECT status, count(*) FROM documents "
                "WHERE deleted_at IS NULL GROUP BY status ORDER BY status"
            )
            rows = cur.fetchall()
            if rows:
                print("  -- document status --")
                for s, n in rows:
                    print(f"  {s:<22} {n:>8}")
        conn.close()
    except Exception as exc:  # noqa: BLE001
        print(f"  UNREACHABLE: {exc}")


def check_qdrant() -> None:
    hr("Qdrant")
    try:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=QDRANT_URL, timeout=10)
        info = client.get_collection(QDRANT_COLLECTION)
        print(f"  collection             {QDRANT_COLLECTION}")
        print(f"  points                 {info.points_count}")
        print(f"  status                 {info.status}")
    except Exception as exc:  # noqa: BLE001
        print(f"  UNREACHABLE: {exc}")


def check_neo4j() -> None:
    hr("Neo4j")
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        with driver.session() as session:
            nodes = session.run(
                "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS c ORDER BY c DESC"
            )
            print("  -- nodes --")
            total_nodes = 0
            for rec in nodes:
                total_nodes += rec["c"]
                print(f"  {str(rec['label']):<22} {rec['c']:>8}")
            rels = session.run(
                "MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC"
            )
            print("  -- relationships --")
            total_rels = 0
            for rec in rels:
                total_rels += rec["c"]
                print(f"  {rec['t']:<22} {rec['c']:>8}")
            print(f"  {'TOTAL nodes':<22} {total_nodes:>8}")
            print(f"  {'TOTAL relationships':<22} {total_rels:>8}")

            # data-quality signals (KG review §11/§12)
            orphans = session.run(
                "MATCH (c:Chunk) WHERE NOT (:Document)-[:CONTAINS]->(c) RETURN count(c) AS c"
            ).single()["c"]
            isolated = session.run(
                "MATCH (e:Entity) WHERE NOT (:Chunk)-[:MENTIONS_ENTITY]->(e) "
                "AND NOT ()-[:REQUIRES]->(e) AND NOT (e)-[:REQUIRES]->() RETURN count(e) AS c"
            ).single()["c"]
            active = session.run(
                "MATCH (d:Document) WHERE d.valid_to IS NULL RETURN count(d) AS c"
            ).single()["c"]
            superseded = session.run(
                "MATCH (d:Document) WHERE d.valid_to IS NOT NULL RETURN count(d) AS c"
            ).single()["c"]
            print("  -- data quality --")
            print(f"  {'orphan chunks':<22} {orphans:>8}  (want 0)")
            print(f"  {'isolated entities':<22} {isolated:>8}  (want 0)")
            print(f"  {'active documents':<22} {active:>8}")
            print(f"  {'superseded documents':<22} {superseded:>8}")
            # relationship + community layers
            cooccur = session.run(
                "MATCH ()-[r:CO_OCCURS_WITH]->() RETURN count(r) AS c"
            ).single()["c"]
            communities = session.run(
                "MATCH (tc:TopicCommunity) RETURN count(tc) AS c"
            ).single()["c"]
            in_community = session.run(
                "MATCH (:Entity)-[:BELONGS_TO]->(:TopicCommunity) RETURN count(*) AS c"
            ).single()["c"]
            print("  -- relationship & topic layers --")
            print(f"  {'co-occurrence edges':<22} {cooccur:>8}")
            print(f"  {'topic communities':<22} {communities:>8}")
            print(f"  {'entities in community':<22} {in_community:>8}")
            if communities == 0 and cooccur > 0:
                print("  (run scripts/build_communities.py to build the topic layer)")
            supernodes = session.run(
                "MATCH (e:Entity)-[r]-() WITH e, count(r) AS deg WHERE deg > 100 "
                "RETURN e.canonical_name AS name, deg ORDER BY deg DESC LIMIT 5"
            )
            sn = [(rec["name"], rec["deg"]) for rec in supernodes]
            if sn:
                print("  -- supernodes (degree > 100) --")
                for name, deg in sn:
                    print(f"  {str(name)[:30]:<30} {deg:>8}")
        driver.close()
    except Exception as exc:  # noqa: BLE001
        print(f"  UNREACHABLE: {exc}")


def check_redis() -> None:
    hr("Redis")
    try:
        import redis

        r = redis.from_url(REDIS_URL, socket_connect_timeout=10)
        info = r.info(section="keyspace")
        print(f"  ping                   {'PONG' if r.ping() else 'FAIL'}")
        for db, stats in info.items():
            print(f"  {db:<22} {stats.get('keys', 0):>8} keys")
    except Exception as exc:  # noqa: BLE001
        print(f"  UNREACHABLE: {exc}")


if __name__ == "__main__":
    check_postgres()
    check_qdrant()
    check_neo4j()
    check_redis()
    print()