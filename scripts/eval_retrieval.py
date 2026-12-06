#!/usr/bin/env python
"""Retrieval-quality evaluation for the RBI KG-RAG platform.

Computes simple, interpretable metrics — Hit@k and MRR — over a small set of
test questions, each labelled with the regulation code(s) the correct answer
should come from. A retrieved chunk counts as "relevant" if any of its
regulation codes is in the question's expected set.

Why these metrics:
  * Hit@k  — "of N questions, how often did a correct-source chunk appear in
             the top k?" The single clearest signal of whether retrieval finds
             the right material. Reported for k = 1, 3, 5.
  * MRR    — "how high did the first correct chunk rank?" (1/rank, averaged).
             Rewards ranking the right answer near the top, not just including
             it somewhere.

This uses regulation-code matching as the relevance signal, so you don't need
to hand-label individual chunks — just tag each question with its expected
regulation code(s), which for RBI is unambiguous (KYC question -> RBI-KYC, etc).

Usage:
    python scripts/eval_retrieval.py                 # run the built-in test set
    python scripts/eval_retrieval.py --limit 10      # retrieve 10 per query
    python scripts/eval_retrieval.py --set my.json   # custom test set (see format)

Custom test-set JSON format:
    [
      {"query": "What is the CRAR for UCBs?", "expected_codes": ["RBI-UCB", "RBI-CAPITAL"]},
      ...
    ]

Env: KGRAG_API_BASE (http://localhost:8000), KGRAG_USERNAME, KGRAG_PASSWORD.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import requests

API_BASE = os.getenv("KGRAG_API_BASE", "http://localhost:8000").rstrip("/")
PREFIX = "/api/v1"
USERNAME = os.getenv("KGRAG_USERNAME", "admin")
PASSWORD = os.getenv("KGRAG_PASSWORD", "admin123")

# Built-in test set. Each question is tagged with the regulation code(s) a
# correct answer should come from. Codes are matched against each retrieved
# chunk's regulation_codes. Extend or replace via --set.
DEFAULT_SET = [
    {"query": "What are the periodic KYC updation timelines for high-risk customers?",
     "expected_codes": ["RBI-KYC"]},
    {"query": "What is the minimum capital adequacy ratio (CRAR) for Urban Co-operative Banks?",
     "expected_codes": ["RBI-UCB", "RBI-CAPITAL"]},
    {"query": "When must a fraud be reported to the RBI by an NBFC?",
     "expected_codes": ["RBI-FRAUD", "RBI-NBFC"]},
    {"query": "What are the provisioning norms for non-performing assets?",
     "expected_codes": ["RBI-IRACP"]},
    {"query": "What is the definition of a wilful defaulter?",
     "expected_codes": ["RBI-RESOLUTION", "RBI-FRAUD"]},
    {"query": "What are the dividend declaration eligibility criteria?",
     "expected_codes": ["RBI-CAPITAL", "RBI-GOV", "RBI-UCB"]},
    {"query": "What are the rules on outsourcing of financial services?",
     "expected_codes": ["RBI-OUTSOURCING"]},
    {"query": "What customer due diligence is required for new accounts?",
     "expected_codes": ["RBI-KYC"]},
    {"query": "What are the SLR requirements for banks?",
     "expected_codes": ["RBI-SLR"]},
    {"query": "What is the resolution framework for stressed assets?",
     "expected_codes": ["RBI-RESOLUTION", "RBI-IRACP"]},
]


def login() -> str:
    r = requests.post(f"{API_BASE}{PREFIX}/auth/login",
                      json={"username": USERNAME, "password": PASSWORD}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def query(token: str, q: str, limit: int) -> list[dict]:
    r = requests.post(f"{API_BASE}{PREFIX}/queries",
                      json={"query": q, "limit": limit},
                      headers={"Authorization": f"Bearer {token}"}, timeout=300)
    r.raise_for_status()
    return r.json().get("chunks", [])


def chunk_is_relevant(chunk: dict, expected: set[str]) -> bool:
    codes = set(chunk.get("regulation_codes") or [])
    return bool(codes & expected)


def evaluate(token: str, test_set: list[dict], limit: int) -> None:
    n = len(test_set)
    hits = {1: 0, 3: 0, 5: 0}
    rr_sum = 0.0
    per_query = []

    for case in test_set:
        q = case["query"]
        expected = set(case["expected_codes"])
        try:
            chunks = query(token, q, limit)
        except Exception as exc:  # noqa: BLE001
            print(f"  [error] {q[:50]}…: {exc}")
            per_query.append((q, expected, None, 0.0))
            continue

        # rank (1-based) of first relevant chunk, or None
        first_rel = None
        for i, ch in enumerate(chunks, start=1):
            if chunk_is_relevant(ch, expected):
                first_rel = i
                break

        if first_rel is not None:
            for k in hits:
                if first_rel <= k:
                    hits[k] += 1
            rr_sum += 1.0 / first_rel

        # what codes actually came back (top chunk) for eyeballing
        top_codes = chunks[0].get("regulation_codes") if chunks else None
        per_query.append((q, expected, first_rel, top_codes))

    print("\n" + "=" * 78)
    print(f"RETRIEVAL EVAL  —  {n} questions, top-{limit} retrieved")
    print("=" * 78)
    print(f"{'Hit@1':>8}: {hits[1]}/{n}  ({hits[1]/n:.0%})   "
          f"(correct-source chunk ranked #1)")
    print(f"{'Hit@3':>8}: {hits[3]}/{n}  ({hits[3]/n:.0%})   "
          f"(in top 3)")
    print(f"{'Hit@5':>8}: {hits[5]}/{n}  ({hits[5]/n:.0%})   "
          f"(in top 5)")
    print(f"{'MRR':>8}: {rr_sum/n:.3f}      "
          f"(1/rank of first correct; 1.0 = always #1)")

    print("\nPer-question (rank of first correct-source chunk):")
    for q, expected, rank, top_codes in per_query:
        status = f"#{rank}" if rank else "MISS"
        print(f"  [{status:>4}] {q[:60]}")
        if rank is None:
            print(f"           expected {sorted(expected)}, top chunk had {top_codes}")

    print("\nNote: 'relevant' = retrieved chunk's regulation_codes overlap the")
    print("question's expected codes. A MISS may be a retrieval gap OR a")
    print("mislabelled expectation — check the expected codes before concluding.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate retrieval quality (Hit@k, MRR)")
    ap.add_argument("--limit", type=int, default=5, help="chunks retrieved per query (default 5)")
    ap.add_argument("--set", dest="path", help="path to a custom test-set JSON file")
    args = ap.parse_args()

    test_set = DEFAULT_SET
    if args.path:
        with open(args.path, encoding="utf-8") as fh:
            test_set = json.load(fh)

    try:
        token = login()
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] login failed: {exc}")
        sys.exit(1)

    print(f"Evaluating {len(test_set)} questions against {API_BASE} "
          f"(first query loads models, be patient)…")
    evaluate(token, test_set, args.limit)


if __name__ == "__main__":
    main()