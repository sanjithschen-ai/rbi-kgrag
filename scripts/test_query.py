#!/usr/bin/env python
"""Quick manual test client for the RBI KG-RAG query API.

Logs in, runs one or more queries against /api/v1/queries, and prints the
returned chunks readably (score, source document, page, which retrieval legs
surfaced each chunk, and a text snippet).

Usage:
    python scripts/test_query.py
    python scripts/test_query.py "What is the CRAR requirement for UCBs?"
    python scripts/test_query.py "KYC timelines" --limit 8
    python scripts/test_query.py "fraud reporting" --codes RBI-NBFC RBI-FRAUD

Env overrides (defaults in parens):
    KGRAG_API_BASE (http://localhost:8000)
    KGRAG_USERNAME (admin)
    KGRAG_PASSWORD (admin123)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
import time

import requests

API_BASE = os.getenv("KGRAG_API_BASE", "http://localhost:8000").rstrip("/")
PREFIX = "/api/v1"
USERNAME = os.getenv("KGRAG_USERNAME", "admin")
PASSWORD = os.getenv("KGRAG_PASSWORD", "admin123")

# A few default questions to try if none is given on the command line.
DEFAULT_QUERIES = [
    "What are the periodic KYC updation timelines for different risk categories of customers?",
    "What is the minimum capital adequacy ratio (CRAR) for Urban Co-operative Banks?",
    "When must a fraud be reported to the RBI by an NBFC?",
]


def login() -> str:
    r = requests.post(
        f"{API_BASE}{PREFIX}/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["access_token"]


def run_query(token: str, query: str, limit: int, codes: list[str] | None) -> dict:
    payload: dict = {"query": query, "limit": limit}
    if codes:
        payload["regulation_codes"] = codes
    r = requests.post(
        f"{API_BASE}{PREFIX}/queries",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=300,  # first call can be slow while models load
    )
    r.raise_for_status()
    return r.json()


def run_answer(token: str, query: str, limit: int, codes: list[str] | None) -> dict:
    payload: dict = {"query": query, "limit": limit}
    if codes:
        payload["regulation_codes"] = codes
    r = requests.post(
        f"{API_BASE}{PREFIX}/queries/answer",
        json=payload,
        headers={"Authorization": f"Bearer {token}"},
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def print_result(query: str, data: dict, elapsed: float) -> None:
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print(f"({elapsed:.1f}s)")
    print("=" * 80)

    chunks = data.get("chunks") or data.get("results") or []
    if not chunks:
        print("No chunks returned. Raw response:")
        print(json.dumps(data, indent=2)[:2000])
        return

    for i, ch in enumerate(chunks, 1):
        score = ch.get("score")
        doc = ch.get("document_filename") or ch.get("document_id") or "?"
        pages = ch.get("page_numbers")
        sources = ch.get("sources") or ch.get("retrieval_sources")
        section = ch.get("section_title") or ch.get("section")
        text = (ch.get("text") or "").strip().replace("\n", " ")
        snippet = textwrap.shorten(text, width=300, placeholder=" …")

        print(f"\n[{i}] score={score}  sources={sources}")
        print(f"    doc: {doc}")
        if section:
            print(f"    section: {section}")
        if pages:
            print(f"    pages: {pages}")
        print(f"    text: {snippet}")

    # graph context, if the API returns it
    gctx = data.get("graph_context")
    if gctx:
        print("\n  graph_context:")
        print("   ", json.dumps(gctx, indent=2)[:1000])


def print_answer(query: str, data: dict, elapsed: float) -> None:
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print(f"({elapsed:.1f}s, model={data.get('model')}, status={data.get('answer_status')})")
    print("=" * 80)

    status = data.get("answer_status")
    if status == "ok":
        print("\nANSWER:\n")
        print(data.get("answer", "").strip())
    else:
        print(f"\n[answer unavailable: {data.get('answer_error')}]")
        print("(retrieval still succeeded — sources below)")

    chunks = data.get("chunks") or []
    print("\nSOURCES (cited as [n] in the answer):")
    for i, ch in enumerate(chunks, 1):
        doc = ch.get("document_filename") or ch.get("document_id") or "?"
        pages = ch.get("page_numbers")
        page_str = f" p.{pages}" if pages else ""
        print(f"  [{i}] {doc}{page_str}  (score={ch.get('score')}, sources={ch.get('sources')})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Test the RBI KG-RAG query API")
    ap.add_argument("query", nargs="?", help="question to ask (omit to run the default set)")
    ap.add_argument("--limit", type=int, default=5, help="max chunks (default 5)")
    ap.add_argument("--codes", nargs="*", help="filter by regulation codes, e.g. RBI-KYC RBI-UCB")
    ap.add_argument("--answer", action="store_true",
                    help="use the LLM answer-synthesis endpoint (/queries/answer)")
    args = ap.parse_args()

    try:
        print(f"Logging in to {API_BASE} as {USERNAME} …")
        token = login()
        print("OK\n")
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] login failed: {exc}")
        sys.exit(1)

    queries = [args.query] if args.query else DEFAULT_QUERIES
    print("Note: the FIRST query can take 60-120s while the embedding/reranker "
          "models load. Subsequent queries are fast.\n")

    for q in queries:
        try:
            t0 = time.time()
            if args.answer:
                data = run_answer(token, q, args.limit, args.codes)
                print_answer(q, data, time.time() - t0)
            else:
                data = run_query(token, q, args.limit, args.codes)
                print_result(q, data, time.time() - t0)
        except requests.HTTPError as exc:
            print(f"\n[error] query failed ({exc.response.status_code}): {q}")
            print(exc.response.text[:1000])
        except Exception as exc:  # noqa: BLE001
            print(f"\n[error] {q}: {exc}")


if __name__ == "__main__":
    main()