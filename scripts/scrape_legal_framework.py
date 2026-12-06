#!/usr/bin/env python
"""Scrape PDFs from the RBI 'Legal Framework' section using Playwright, sorting
each PDF into a category subfolder that mirrors RBI's own classification
(Commercial Banks, Foreign Exchange Management, Local Area Banks, Urban
Co-operative Banks, Non-Banking Financial Companies, etc.).

Master Directions are intentionally EXCLUDED (already obtained separately).

Output layout:
    raw_pdfs/
      Commercial Banks/
        <doc>.pdf
      Foreign Exchange Management/
        <doc>.pdf
      Urban Co-operative Banks/
        ...
      _Uncategorised/         <- anything whose category couldn't be inferred

Design:
  * Category comes from RBI's page structure: the scraper records the category
    heading/section under which each PDF link appears and uses that as the
    subfolder. Falls back to keyword inference from the title, then
    "_Uncategorised".
  * Resumable: a JSON manifest records each PDF (url, title, date, category,
    sha256, file). Re-running skips files already done.
  * De-duplicating by content hash across ALL subfolders, so a PDF you already
    have (e.g. a Master Direction) is never written twice.
  * Polite: randomised delays, real user-agent, bounded retries.

Usage:
    pip install playwright && playwright install chromium
    python scripts/scrape_legal_framework.py --dry-run --headed   # inspect first
    python scripts/scrape_legal_framework.py                       # download
    python scripts/scrape_legal_framework.py --out raw_pdfs
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

try:
    from playwright.async_api import async_playwright
except ImportError:
    sys.exit("Playwright not installed. Run: pip install playwright && playwright install chromium")

BASE = "https://www.rbi.org.in"

# Legal Framework sub-section landing pages (Master Directions excluded).
# If a section returns nothing, open the Legal Framework menu in a browser,
# copy the sub-section URL, and replace it here.
SECTIONS = {
    "Act": f"{BASE}/Scripts/Act.aspx",
    "Rules": f"{BASE}/Scripts/Rules.aspx",
    "Regulations": f"{BASE}/Scripts/Regulations.aspx",
    "Schemes": f"{BASE}/Scripts/BS_ViewSchemes.aspx",
    "AmendmentDirectionsDoR": f"{BASE}/Scripts/BS_ViewAmendmentDirections.aspx",
}

EXCLUDE_PATTERNS = [
    re.compile(r"master\s*direction", re.I),
    re.compile(r"MasterDirection", re.I),
    re.compile(r"BS_ViewMasDirections", re.I),
]

# RBI's standard regulated-entity categories (the folder names from the existing
# layout). Used to (a) normalise a captured heading to a canonical folder, and
# (b) infer a category from the PDF title when no heading was captured.
CATEGORY_KEYWORDS = {
    "Commercial Banks": ["commercial bank"],
    "Cooperative Banking": ["co-operative bank", "cooperative bank", "co operative"],
    "Urban Co-operative Banks": ["urban co-operative", "urban cooperative", "ucb"],
    "Rural Co-operative Banks": ["rural co-operative", "rural cooperative"],
    "Regional Rural Banks": ["regional rural", "rrb"],
    "Local Area Banks": ["local area bank"],
    "Small Finance Banks": ["small finance bank"],
    "Payments Banks": ["payments bank", "payment bank"],
    "Non-Banking Financial Companies": ["non-banking financial", "nbfc", "non banking financial"],
    "Non-Banking": ["non-banking", "non banking"],
    "Foreign Exchange Management": ["foreign exchange", "fema", "fed master", "liberalised remittance"],
    "Financial Market": ["financial market", "money market", "government securities", "g-sec"],
    "Payment and Settlement System": ["payment and settlement", "pss", "dpss", "payment system"],
    "Credit Information Companies": ["credit information"],
    "Consumer Education and Protection": ["consumer education", "consumer protection", "ombudsman"],
    "Financial Inclusion and Development": ["financial inclusion", "priority sector"],
    "Issuer of Currency": ["issuer of currency", "currency", "banknote", "clean note"],
    "All India Financial Institutions": ["all india financial institution", "aifi"],
    "Asset Reconstruction Companies": ["asset reconstruction", "arc", "securitisation"],
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

PDF_RE = re.compile(r"\.pdf(\?|$)", re.I)
DATE_RE = re.compile(r"(\d{1,2}\s+\w+\s+\d{4}|\w+\s+\d{1,2},?\s+\d{4})")


def is_excluded(text: str) -> bool:
    return any(p.search(text or "") for p in EXCLUDE_PATTERNS)


def normalise_category(raw: str | None) -> str | None:
    """Map a captured heading/section string to a canonical folder name."""
    if not raw:
        return None
    low = raw.lower()
    # most specific first (UCB before generic co-operative, etc.)
    order = [
        "Urban Co-operative Banks", "Rural Co-operative Banks", "Regional Rural Banks",
        "Small Finance Banks", "Payments Banks", "Local Area Banks",
        "Non-Banking Financial Companies", "Commercial Banks", "Cooperative Banking",
        "Foreign Exchange Management", "Payment and Settlement System",
        "Credit Information Companies", "Consumer Education and Protection",
        "Financial Inclusion and Development", "Issuer of Currency", "Financial Market",
        "All India Financial Institutions", "Asset Reconstruction Companies", "Non-Banking",
    ]
    for cat in order:
        for kw in CATEGORY_KEYWORDS[cat]:
            if kw in low:
                return cat
    return None


def infer_category(title: str, captured: str | None, section: str) -> str:
    """Decide the folder: captured heading first, then title keywords, else
    a section-named bucket, else _Uncategorised."""
    return (
        normalise_category(captured)
        or normalise_category(title)
        or "_Uncategorised"
    )


def safe_filename(title: str, url: str) -> str:
    base = (title or "").strip() or Path(urlparse(url).path).stem
    base = re.sub(r"[^\w\s.\-–—()&,]", "", base)
    base = re.sub(r"\s+", " ", base).strip()[:180]
    return (base or "rbi_document") + ".pdf"


def load_manifest(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"items": [], "by_url": {}, "by_hash": {}}


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def existing_hashes(folder: Path) -> set[str]:
    hashes = set()
    for p in folder.rglob("*.pdf"):
        try:
            hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
        except Exception:
            continue
    return hashes


async def collect_pdf_links(page, section_name: str, section_url: str) -> list[dict]:
    """Visit a section page; return {url, title, date, captured_category} for
    every PDF link, capturing the nearest preceding heading as the category."""
    found: dict[str, dict] = {}

    async def harvest(url: str, depth: int):
        try:
            await page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except Exception as exc:
            print(f"  ! could not open {url}: {str(exc)[:80]}")
            return
        await page.wait_for_timeout(800)

        # For each anchor, also grab the nearest preceding heading text so we can
        # attribute a category from RBI's own on-page section structure.
        anchors = await page.evaluate(
            """() => {
                function nearestHeading(el){
                  let n = el;
                  while (n) {
                    let p = n.previousElementSibling;
                    while (p) {
                      if (/^H[1-6]$/.test(p.tagName) || p.classList.contains('tableheader')
                          || (p.tagName==='B') || (p.tagName==='STRONG')
                          || (p.tagName==='TD' && p.colSpan>1)) {
                        const t=(p.innerText||p.textContent||'').trim();
                        if (t && t.length<120) return t;
                      }
                      p = p.previousElementSibling;
                    }
                    n = n.parentElement;
                  }
                  return null;
                }
                return Array.from(document.querySelectorAll('a[href]')).map(a => ({
                  href: a.getAttribute('href'),
                  text: (a.innerText||a.textContent||'').trim(),
                  heading: nearestHeading(a)
                }));
            }"""
        )

        for a in anchors:
            href = a.get("href") or ""
            text = a.get("text") or ""
            heading = a.get("heading")
            if not href:
                continue
            full = urljoin(url, href)
            if is_excluded(full) or is_excluded(text) or is_excluded(heading or ""):
                continue
            if PDF_RE.search(full):
                if full not in found:
                    dm = DATE_RE.search(text)
                    found[full] = {
                        "url": full,
                        "title": text or Path(urlparse(full).path).stem,
                        "date": dm.group(1) if dm else None,
                        "section": section_name,
                        "captured_category": heading,
                    }
            elif depth == 0:
                low = (href + " " + text).lower()
                if full.startswith(BASE) and any(
                    k in low for k in ("notification", "viewbulletin", "viewdetail", "id=", "annex")
                ) and not is_excluded(full):
                    await harvest(full, depth + 1)

    await harvest(section_url, 0)
    return list(found.values())


async def download_pdf(context, url: str, retries: int = 3):
    for attempt in range(1, retries + 1):
        try:
            resp = await context.request.get(url, timeout=90000)
            if not resp.ok:
                raise RuntimeError(f"HTTP {resp.status}")
            body = await resp.body()
            if not body or body[:4] != b"%PDF":
                raise RuntimeError("not a PDF payload")
            return body
        except Exception as exc:
            if attempt == retries:
                print(f"  x failed {url}: {str(exc)[:80]}")
                return None
            await asyncio.sleep(1.5 * attempt)
    return None


async def run(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)

    seen_urls = set(manifest["by_url"].keys())
    seen_hashes = set(manifest["by_hash"].keys()) | existing_hashes(out_dir)
    print(f"Output: {out_dir.resolve()}")
    print(f"Already known: {len(seen_urls)} urls · {len(seen_hashes)} hashes on disk\n")

    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=not args.headed)
        context = await browser.new_context(user_agent=USER_AGENT, accept_downloads=True)
        page = await context.new_page()

        all_items: list[dict] = []
        for name, url in SECTIONS.items():
            print(f"== Section: {name} ==")
            items = await collect_pdf_links(page, name, url)
            print(f"   found {len(items)} PDF link(s)")
            all_items.extend(items)
            await page.wait_for_timeout(int(random.uniform(700, 1500)))

        uniq = {}
        for it in all_items:
            uniq.setdefault(it["url"], it)
        candidates = list(uniq.values())

        # attach inferred category to each
        for it in candidates:
            it["category"] = infer_category(it["title"], it.get("captured_category"), it["section"])

        # summary of category distribution
        from collections import Counter
        dist = Counter(it["category"] for it in candidates)
        print(f"\nTotal unique PDF candidates (excl. Master Directions): {len(candidates)}")
        print("By category:")
        for cat, n in dist.most_common():
            print(f"   {n:>4}  {cat}")

        if args.dry_run:
            print("\nSample:")
            for it in candidates[:40]:
                print(f"  [{it['category']}] {it['title'][:60]}")
            print("\n(dry run — nothing downloaded)")
            await browser.close()
            return

        downloaded = skipped = dupes = failed = 0
        for i, it in enumerate(candidates, 1):
            if it["url"] in seen_urls:
                skipped += 1
                continue
            body = await download_pdf(context, it["url"])
            if not body:
                failed += 1
                continue
            digest = hashlib.sha256(body).hexdigest()
            if digest in seen_hashes:
                dupes += 1
                manifest["by_url"][it["url"]] = {"duplicate_of_hash": digest}
                continue

            cat_dir = out_dir / it["category"]
            cat_dir.mkdir(parents=True, exist_ok=True)
            target = cat_dir / safe_filename(it["title"], it["url"])
            n = 2
            while target.exists():
                target = cat_dir / f"{target.stem} ({n}).pdf"
                n += 1
            target.write_bytes(body)

            rel = str(target.relative_to(out_dir))
            it["sha256"] = digest
            it["bytes"] = len(body)
            it["file"] = rel
            manifest["items"].append(it)
            manifest["by_url"][it["url"]] = {"file": rel, "sha256": digest}
            manifest["by_hash"][digest] = rel
            seen_urls.add(it["url"])
            seen_hashes.add(digest)
            downloaded += 1
            print(f"  [{i}/{len(candidates)}] ✓ {rel}  ({len(body)//1024} KB)")

            save_manifest(manifest_path, manifest)
            await asyncio.sleep(random.uniform(*args.delay))

        await browser.close()

    print(f"\nDone. downloaded={downloaded} duplicate={dupes} skipped={skipped} failed={failed}")
    print(f"Manifest: {manifest_path.resolve()}")


def main():
    ap = argparse.ArgumentParser(description="Scrape RBI Legal Framework PDFs into category folders (excludes Master Directions)")
    ap.add_argument("--out", default="raw_pdfs", help="output folder (default raw_pdfs)")
    ap.add_argument("--manifest", default="scrape_manifest.json")
    ap.add_argument("--dry-run", action="store_true", help="list + categorise without downloading")
    ap.add_argument("--headed", action="store_true", help="show the browser")
    ap.add_argument("--delay", nargs=2, type=float, default=(1.0, 2.5), metavar=("MIN", "MAX"))
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()