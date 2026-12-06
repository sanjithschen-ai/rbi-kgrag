#!/usr/bin/env python
"""Queue all pending/failed documents for (re)ingestion via Celery.

Run from the HOST (Windows / WSL2) against the dockerized stack:

    python scripts/reprocess_all.py --dry-run
    python scripts/reprocess_all.py --limit 3
    python scripts/reprocess_all.py --all

Fixes encoded here (do not "simplify" them away):
  * Connects to 127.0.0.1 explicitly — NOT "localhost". Docker Desktop's
    IPv6 port proxy (::1) is flaky under load on Windows and intermittently
    refuses connections; forcing IPv4 avoids it entirely.
  * connect_timeout=10 plus 3 retries with backoff for the same reason.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import uuid

import psycopg2
from celery import Celery

# --- Host-side connection settings (override via env if needed) -------------
PG_HOST = os.getenv("KGRAG_PG_HOST", "127.0.0.1")  # IPv4 on purpose, see module docstring
PG_PORT = int(os.getenv("KGRAG_PG_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "kgrag_db")
PG_USER = os.getenv("POSTGRES_USER", "kgrag_user")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "kgrag_password_dev")

BROKER_URL = os.getenv("REDIS_CELERY_BROKER", "redis://127.0.0.1:6379/1")

CONNECT_RETRIES = 3
CONNECT_TIMEOUT = 10  # seconds

REPROCESSABLE_STATUSES = ("pending", "failed")


def connect_with_retries() -> psycopg2.extensions.connection:
    last_err: Exception | None = None
    for attempt in range(1, CONNECT_RETRIES + 1):
        try:
            conn = psycopg2.connect(
                host=PG_HOST,
                port=PG_PORT,
                dbname=PG_DB,
                user=PG_USER,
                password=PG_PASSWORD,
                connect_timeout=CONNECT_TIMEOUT,
            )
            conn.autocommit = False
            return conn
        except psycopg2.OperationalError as exc:
            last_err = exc
            wait = 2 * attempt
            print(f"[warn] postgres connect attempt {attempt}/{CONNECT_RETRIES} failed: {exc}")
            if attempt < CONNECT_RETRIES:
                print(f"[warn] retrying in {wait}s ...")
                time.sleep(wait)
    print(f"[fatal] could not connect to postgres at {PG_HOST}:{PG_PORT}: {last_err}")
    sys.exit(1)


def fetch_documents(conn, include_completed: bool, limit: int | None):
    statuses = list(REPROCESSABLE_STATUSES)
    if include_completed:
        statuses += ["completed", "extracting", "chunking", "embedding", "indexing_graph"]
    placeholders = ",".join(["%s"] * len(statuses))
    sql = (
        "SELECT id, filename, status FROM documents "
        f"WHERE deleted_at IS NULL AND status IN ({placeholders}) "
        "ORDER BY created_at ASC"
    )
    params: list = statuses
    if limit:
        sql += " LIMIT %s"
        params = statuses + [limit]
    with conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def create_job(conn, document_id: str, task_id: str) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO processing_jobs
                (id, document_id, job_type, status, celery_task_id, created_at, updated_at)
            VALUES (%s, %s, 'reprocess', 'queued', %s, now(), now())
            """,
            (str(uuid.uuid4()), document_id, task_id),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue documents for ingestion")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="queue every document regardless of status")
    group.add_argument("--limit", type=int, help="queue at most N pending/failed documents")
    parser.add_argument("--dry-run", action="store_true", help="list documents without queueing")
    args = parser.parse_args()

    conn = connect_with_retries()
    docs = fetch_documents(conn, include_completed=args.all, limit=args.limit)

    if not docs:
        print("Nothing to do: no matching documents found.")
        return

    print(f"Found {len(docs)} document(s):")
    for doc_id, filename, docstatus in docs:
        print(f"  - {doc_id}  [{docstatus:>10}]  {filename}")

    if args.dry_run:
        print("\n--dry-run: nothing queued.")
        return

    celery = Celery("kgrag", broker=BROKER_URL)
    queued = 0
    for doc_id, filename, _ in docs:
        result = celery.send_task(
            "app.celery_app.ingest_document_task",
            args=[str(doc_id)],
            queue="ingestion",
        )
        create_job(conn, str(doc_id), result.id)
        queued += 1
        print(f"[queued] {filename} -> task {result.id}")

    conn.commit()
    conn.close()
    print(f"\nDone. Queued {queued} document(s) on the 'ingestion' queue.")
    print("Watch progress with: docker logs -f kgrag_worker")


if __name__ == "__main__":
    main()
