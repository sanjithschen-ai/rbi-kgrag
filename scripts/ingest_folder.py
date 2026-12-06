#!/usr/bin/env python
"""Bulk-register and queue every PDF in the rbi_master_directions folder tree.

Expected layout (place the folder INSIDE ./raw_pdfs so containers can see it):

    raw_pdfs/
      rbi_master_directions/
        All India Financial Institutions/   *.pdf
        Asset Reconstruction Companies/     *.pdf
        ...                                 (22 category folders)

Each subfolder name becomes the document's institutional category. The script:
  1. Upserts the 22 institutional categories into the `regulations` table.
  2. Walks every PDF, computes SHA-256, skips already-registered checksums.
  3. Inserts document rows with the CONTAINER path (/data/raw_pdfs/...).
  4. Queues an ingestion task per new document (unless --no-queue).

Usage (from project root, stack running):
    python scripts/ingest_folder.py --dry-run
    python scripts/ingest_folder.py
    python scripts/ingest_folder.py --limit 10          # smoke-test batch
    python scripts/ingest_folder.py --category "Urban Co-operative Banks"

Connection fixes (same as reprocess_all.py): IPv4 127.0.0.1, 10 s connect
timeout, 3 retries — Docker Desktop's IPv6 proxy is flaky on Windows.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import uuid
from pathlib import Path

import psycopg2
from psycopg2.extras import Json

PG_HOST = os.getenv("KGRAG_PG_HOST", "127.0.0.1")  # IPv4 on purpose
PG_PORT = int(os.getenv("KGRAG_PG_PORT", "5432"))
PG_DB = os.getenv("POSTGRES_DB", "kgrag_db")
PG_USER = os.getenv("POSTGRES_USER", "kgrag_user")
PG_PASSWORD = os.getenv("POSTGRES_PASSWORD", "kgrag_password_dev")
BROKER_URL = os.getenv("REDIS_CELERY_BROKER", "redis://127.0.0.1:6379/1")

HOST_RAW_ROOT = Path(os.getenv("HOST_RAW_PDF_DIR", "./raw_pdfs")).resolve()
CONTAINER_RAW_ROOT = os.getenv("CONTAINER_RAW_PDF_DIR", "/data/raw_pdfs")
DEFAULT_FOLDER = "rbi_master_directions"

# The 22 institutional categories — folder name -> (code, description)
CATEGORY_MAP: dict[str, tuple[str, str]] = {
    "All India Financial Institutions": ("RBI-AIFI", "Master Directions applicable to All India Financial Institutions (EXIM, NABARD, NHB, SIDBI, NaBFID)."),
    "Asset Reconstruction Companies": ("RBI-ARC", "Master Directions governing Asset Reconstruction Companies under the SARFAESI Act."),
    "Banker and Debt Manager to Government": ("RBI-BDMG", "Directions on RBI's role as banker and debt manager to Central and State Governments."),
    "Banker to Governments and Banks": ("RBI-BGB", "Directions on banker-to-government and banker-to-banks functions."),
    "Co-operative Banking": ("RBI-COOP", "Master Directions applicable to the co-operative banking sector generally."),
    "Commercial Banking": ("RBI-CBKG", "Master Directions on commercial banking operations and conduct."),
    "Commercial Banks": ("RBI-CBNK", "Master Directions applicable to scheduled commercial banks."),
    "Consumer Education and Protection": ("RBI-CEP", "Customer service, grievance redress, ombudsman and consumer protection directions."),
    "Credit Information Companies": ("RBI-CIC", "Directions for Credit Information Companies under the CICRA framework."),
    "Deposit Insurance": ("RBI-DICGC", "Deposit Insurance and Credit Guarantee Corporation Act, rules and regulations."),
    "RBI Internal": ("RBI-INTERNAL", "RBI staff/internal regulations: provident fund, gratuity, pension, general regulations."),
    "Financial Inclusion and Development": ("RBI-FID", "Priority sector, financial inclusion and developmental banking directions."),
    "Financial Market": ("RBI-FMKT", "Financial markets directions: money, G-sec, forex and derivatives markets."),
    "Foreign Exchange Management": ("RBI-FEMA", "Master Directions issued under the Foreign Exchange Management Act, 1999."),
    "Issuer of Currency": ("RBI-IOC", "Currency management, note refund and clean note policy directions."),
    "Local Area Banks": ("RBI-LAB", "Master Directions applicable to Local Area Banks."),
    "Non-Banking": ("RBI-NBKG", "Directions for the non-banking financial sector generally."),
    "Non-Banking Financial Companies": ("RBI-NBFC", "Master Directions for NBFCs including Scale Based Regulation."),
    "Payment and Settlement System": ("RBI-DPSS", "Payment and settlement systems directions: PPIs, aggregators, card networks."),
    "Payments Banks": ("RBI-PB", "Operating and licensing directions for Payments Banks."),
    "Regional Rural Banks": ("RBI-RRB", "Master Directions applicable to Regional Rural Banks."),
    "Rural Co-operative Banks": ("RBI-RCB", "Directions for State and District Central Co-operative Banks."),
    "Small Finance Banks": ("RBI-SFB", "Operating and licensing directions for Small Finance Banks."),
    "Urban Co-operative Banks": ("RBI-UCB", "Master Directions applicable to primary (urban) co-operative banks."),
}


def connect_with_retries():
    last = None
    for attempt in range(1, 4):
        try:
            conn = psycopg2.connect(
                host=PG_HOST, port=PG_PORT, dbname=PG_DB,
                user=PG_USER, password=PG_PASSWORD, connect_timeout=10,
            )
            conn.autocommit = False
            return conn
        except psycopg2.OperationalError as exc:
            last = exc
            print(f"[warn] postgres connect attempt {attempt}/3 failed: {exc}")
            if attempt < 3:
                time.sleep(2 * attempt)
    print(f"[fatal] could not connect to postgres at {PG_HOST}:{PG_PORT}: {last}")
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def seed_categories(conn) -> None:
    with conn.cursor() as cur:
        for folder, (code, description) in CATEGORY_MAP.items():
            cur.execute(
                """
                INSERT INTO regulations (id, code, title, category, description, created_at, updated_at)
                VALUES (%s, %s, %s, 'Institutional Category', %s, now(), now())
                ON CONFLICT (code) DO UPDATE
                    SET title = EXCLUDED.title,
                        description = EXCLUDED.description,
                        updated_at = now()
                """,
                (str(uuid.uuid4()), code, folder, description),
            )
    print(f"[ok] upserted {len(CATEGORY_MAP)} institutional categories into regulations")


def existing_checksums(conn) -> set[str]:
    with conn.cursor() as cur:
        cur.execute("SELECT checksum_sha256 FROM documents WHERE checksum_sha256 IS NOT NULL")
        return {row[0] for row in cur.fetchall()}


def to_container_path(host_path: Path) -> str:
    rel = host_path.resolve().relative_to(HOST_RAW_ROOT)
    return f"{CONTAINER_RAW_ROOT}/{rel.as_posix()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk-ingest the rbi_master_directions folder tree")
    parser.add_argument("--root", default=str(HOST_RAW_ROOT / DEFAULT_FOLDER),
                        help=f"folder to walk (default: {HOST_RAW_ROOT / DEFAULT_FOLDER})")
    parser.add_argument("--category", help="ingest only this category subfolder")
    parser.add_argument("--limit", type=int, help="register at most N new PDFs")
    parser.add_argument("--dry-run", action="store_true", help="scan and report without writing/queueing")
    parser.add_argument("--no-queue", action="store_true", help="register documents but don't queue Celery tasks")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[fatal] folder not found: {root}")
        print(f"        Place your corpus at: {HOST_RAW_ROOT / DEFAULT_FOLDER}")
        sys.exit(1)
    try:
        root.relative_to(HOST_RAW_ROOT)
    except ValueError:
        print(f"[fatal] {root} is outside {HOST_RAW_ROOT} — containers can't see it.")
        print(f"        Move the folder under {HOST_RAW_ROOT} (it's bind-mounted at {CONTAINER_RAW_ROOT}).")
        sys.exit(1)

    # scan
    pdfs: list[tuple[Path, str, str]] = []  # (path, folder_name, code)
    unknown_folders: set[str] = set()
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        if args.category and sub.name != args.category:
            continue
        mapped = CATEGORY_MAP.get(sub.name)
        if not mapped:
            unknown_folders.add(sub.name)
        code = mapped[0] if mapped else None
        for pdf in sorted(sub.rglob("*.pdf")):
            pdfs.append((pdf, sub.name, code))
    # PDFs directly under root (uncategorised)
    for pdf in sorted(root.glob("*.pdf")):
        pdfs.append((pdf, "Uncategorised", None))

    if unknown_folders:
        print(f"[warn] folders without a category mapping (still ingested, code=None): {sorted(unknown_folders)}")
    print(f"Scanned {root}")
    print(f"Found {len(pdfs)} PDF(s) across {len({f for _, f, _ in pdfs})} folder(s)")

    conn = connect_with_retries()
    if not args.dry_run:
        seed_categories(conn)

    known = existing_checksums(conn)
    new_docs: list[tuple[str, Path, str, str | None]] = []  # (doc_id, path, folder, code)
    skipped = 0
    for pdf, folder, code in pdfs:
        checksum = sha256_file(pdf)
        if checksum in known:
            skipped += 1
            continue
        known.add(checksum)
        doc_id = str(uuid.uuid4())
        new_docs.append((doc_id, pdf, folder, code))
        if args.dry_run:
            print(f"  [new] {folder} / {pdf.name}")
        else:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents
                        (id, filename, original_filename, file_path, file_size_bytes,
                         checksum_sha256, status, language, tags, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, 'pending', 'en', %s, now(), now())
                    """,
                    (
                        doc_id, pdf.name, pdf.name, to_container_path(pdf),
                        pdf.stat().st_size, checksum,
                        Json({
                            "source": "rbi_master_directions",
                            "source_category": folder,
                            "category_code": code,
                        }),
                    ),
                )
        if args.limit and len(new_docs) >= args.limit:
            print(f"[info] --limit {args.limit} reached, stopping scan")
            break

    print(f"\nNew: {len(new_docs)}   Already registered (checksum match): {skipped}")

    if args.dry_run:
        conn.rollback()
        conn.close()
        print("--dry-run: nothing written or queued.")
        return

    conn.commit()

    if args.no_queue or not new_docs:
        conn.close()
        if new_docs:
            print("Registered without queueing. Queue later with: python scripts/reprocess_all.py --all")
        return

    from celery import Celery

    celery = Celery("kgrag", broker=BROKER_URL)
    for doc_id, pdf, folder, _ in new_docs:
        result = celery.send_task(
            "app.celery_app.ingest_document_task", args=[doc_id], queue="ingestion",
        )
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO processing_jobs
                    (id, document_id, job_type, status, celery_task_id, created_at, updated_at)
                VALUES (%s, %s, 'ingest', 'queued', %s, now(), now())
                """,
                (str(uuid.uuid4()), doc_id, result.id),
            )
        print(f"[queued] {folder} / {pdf.name}")
    conn.commit()
    conn.close()
    print(f"\nDone. Queued {len(new_docs)} document(s). Watch: docker logs -f kgrag_worker")


if __name__ == "__main__":
    main()