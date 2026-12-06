#!/usr/bin/env python
"""Triage the _Uncategorised PDFs the scraper couldn't classify.

The scraper dumped many files into raw_pdfs/_Uncategorised with opaque
filenames (1CONT2205…pdf, PR2091…pdf, T_BULL…pdf). Some are genuine
legal-framework documents (Acts, Rules, Regulations); many are NOT — bulletins,
press releases, and fragments that would pollute a compliance knowledge graph.

This script reads each PDF's actual CONTENT (title text on page 1) — not the
filename — and classifies it:

  * keep   — looks like an Act / Rules / Regulations / Directions / Scheme,
             with a proposed category folder
  * skip   — looks like a bulletin, press release, speech, or a fragment
             (Annex / Schedule / single-page snippet)
  * review — uncertain; left for you to eyeball

It writes a triage_report.csv you can inspect, and (only with --apply) MOVES
the keepers into their proposed category folders under raw_pdfs/, leaving the
skips in place. Nothing is deleted, ever.

Usage:
    pip install pypdf
    python scripts/triage_uncategorised.py                  # report only
    python scripts/triage_uncategorised.py --apply          # move keepers
    python scripts/triage_uncategorised.py --dir raw_pdfs/_Uncategorised
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    sys.exit("pypdf not installed. Run: pip install pypdf")

# --- signals -------------------------------------------------------------
# Filename/content patterns that mark NON-legal-framework content to skip.
SKIP_NAME = [
    re.compile(r"T_BULL", re.I),       # bulletin articles
    re.compile(r"^PR\d", re.I),        # press releases (PR####)
    re.compile(r"\bbulletin\b", re.I),
    re.compile(r"press\s*release", re.I),
    re.compile(r"^Annex", re.I),       # fragments
    re.compile(r"^Schedule\s*\d", re.I),
]
SKIP_CONTENT = [
    re.compile(r"press\s+release", re.I),
    re.compile(r"RBI\s+Bulletin", re.I),
    re.compile(r"\bspeech\b", re.I),
    re.compile(r"monetary\s+policy\s+statement", re.I),
]
# Content patterns that mark a genuine legal-framework document to keep.
KEEP_CONTENT = [
    re.compile(r"\bAct,?\s+\d{4}\b", re.I),
    re.compile(r"\bRules,?\s+\d{4}\b", re.I),
    re.compile(r"\bRegulations,?\s+\d{4}\b", re.I),
    re.compile(r"\bDirections?,?\s+\d{4}\b", re.I),
    re.compile(r"\bScheme\b", re.I),
    re.compile(r"in\s+exercise\s+of\s+the\s+powers\s+conferred", re.I),  # classic statutory preamble
    re.compile(r"notification", re.I),
]

# Category inference from content (reuses the scraper's scheme).
CATEGORY_KEYWORDS = {
    "Foreign Exchange Management": ["foreign exchange", "fema", "liberalised remittance", "overseas investment"],
    "Financial Market": ["government securities", "g-sec", "money market", "financial market"],
    "Payment and Settlement System": ["payment and settlement", "payments regulatory", "payment system"],
    "Credit Information Companies": ["credit information"],
    "Non-Banking Financial Companies": ["non-banking financial", "nbfc"],
    "Urban Co-operative Banks": ["urban co-operative", "urban cooperative"],
    "Issuer of Currency": ["note issue", "banknote", "currency"],
    "Deposit Insurance": ["deposit insurance", "credit guarantee"],
    "RBI Internal / Staff": ["provident fund", "gratuity", "pension", "superannuation", "employees"],
    "Governance": ["general regulations", "board for financial supervision", "monetary policy committee", "scheduled bank regulations"],
}


def first_page_text(path: Path, pages: int = 2) -> str:
    try:
        reader = PdfReader(str(path))
        txt = []
        for i, pg in enumerate(reader.pages[:pages]):
            txt.append(pg.extract_text() or "")
        return "\n".join(txt)
    except Exception:
        return ""


def page_count(path: Path) -> int:
    try:
        return len(PdfReader(str(path)).pages)
    except Exception:
        return 0


def infer_category(text: str) -> str | None:
    low = text.lower()
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(k in low for k in kws):
            return cat
    return None


def classify(path: Path) -> dict:
    name = path.name
    text = first_page_text(path)
    npages = page_count(path)
    title = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 12), name)[:160]

    # skip by filename
    if any(p.search(name) for p in SKIP_NAME):
        return {"verdict": "skip", "reason": "filename pattern (bulletin/PR/fragment)",
                "title": title, "pages": npages, "category": ""}
    # skip by content
    if any(p.search(text) for p in SKIP_CONTENT):
        return {"verdict": "skip", "reason": "content looks like bulletin/press/speech",
                "title": title, "pages": npages, "category": ""}
    # very short = likely fragment
    if npages <= 1 and not any(p.search(text) for p in KEEP_CONTENT):
        return {"verdict": "skip", "reason": "single page, no legal markers (fragment)",
                "title": title, "pages": npages, "category": ""}
    # keep by content
    if any(p.search(text) for p in KEEP_CONTENT):
        return {"verdict": "keep", "reason": "legal-framework markers in content",
                "title": title, "pages": npages, "category": infer_category(text) or "_NeedsCategory"}
    # otherwise uncertain
    return {"verdict": "review", "reason": "no clear signal",
            "title": title, "pages": npages, "category": infer_category(text) or ""}


def main():
    ap = argparse.ArgumentParser(description="Triage _Uncategorised RBI PDFs by content")
    ap.add_argument("--dir", default="raw_pdfs/_Uncategorised", help="folder to triage")
    ap.add_argument("--out", default="triage_report.csv", help="report CSV path")
    ap.add_argument("--apply", action="store_true",
                    help="MOVE 'keep' files into their proposed category folders")
    args = ap.parse_args()

    src = Path(args.dir)
    if not src.is_dir():
        sys.exit(f"Not a folder: {src.resolve()}")

    pdfs = sorted(src.glob("*.pdf"))
    print(f"Triaging {len(pdfs)} PDF(s) in {src.resolve()}\n")

    rows = []
    counts = {"keep": 0, "skip": 0, "review": 0}
    for pdf in pdfs:
        r = classify(pdf)
        counts[r["verdict"]] += 1
        rows.append({"file": pdf.name, **r})

    # write report
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "verdict", "category", "pages", "reason", "title"])
        w.writeheader()
        w.writerows(rows)

    print(f"Verdicts: keep={counts['keep']}  skip={counts['skip']}  review={counts['review']}")
    print(f"Report: {Path(args.out).resolve()}")
    print("\nKeepers (proposed category):")
    for r in rows:
        if r["verdict"] == "keep":
            print(f"  → [{r['category']}] {r['title'][:70]}")
    if counts["review"]:
        print("\nNeeds your review:")
        for r in rows:
            if r["verdict"] == "review":
                print(f"  ? {r['file']}  —  {r['title'][:70]}")

    if not args.apply:
        print("\n(report only — re-run with --apply to MOVE keepers into category folders)")
        return

    # apply: move keepers into raw_pdfs/<category>/
    root = src.parent  # raw_pdfs
    moved = 0
    for r in rows:
        if r["verdict"] != "keep":
            continue
        cat = r["category"] or "_NeedsCategory"
        dest_dir = root / cat
        dest_dir.mkdir(parents=True, exist_ok=True)
        src_path = src / r["file"]
        dest = dest_dir / r["file"]
        n = 2
        while dest.exists():
            dest = dest_dir / f"{dest.stem} ({n}).pdf"
            n += 1
        shutil.move(str(src_path), str(dest))
        moved += 1
    print(f"\nMoved {moved} keeper(s) into category folders under {root.resolve()}.")
    print("Review files left in place. 'skip' files untouched. Nothing deleted.")
    print("Next: ingest the newly-populated category folders, then re-run any "
          "with category '_NeedsCategory' after sorting them.")


if __name__ == "__main__":
    main()