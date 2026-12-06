"""MonitorService — glue between the scraper and the ingestion pipeline.

For each scraped PDF link:
  1. skip if the URL is already indexed and content hash is unchanged
  2. download the binary, compute SHA256
  3. skip if that hash is already known (duplicate under a new URL)
  4. save to RAW_PDF_DIR/rbi/, register via DocumentService, queue ingestion
"""
from __future__ import annotations

import re
from pathlib import Path

import structlog

from app.config import get_settings
from app.database import get_session_factory
from app.monitoring.change_detector import ChangeDetector, sha256_bytes
from app.monitoring.rbi_scraper import RBIScraper
from app.services.document_service import DocumentService

log = structlog.get_logger(__name__)

MAX_NEW_PER_CYCLE = 25  # safety valve so a portal redesign can't flood the queue


def _safe_filename(title: str, url: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", title)[:120].strip("_") or "rbi_document"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base


class MonitorService:
    def __init__(self):
        self.scraper = RBIScraper()
        self.documents = DocumentService()

    async def run_cycle(self, source: str) -> dict:
        """One monitoring pass for a source. Returns summary stats."""
        scraped = self.scraper.scrape(source)
        stats = {"source": source, "seen": len(scraped), "new": 0, "changed": 0, "skipped": 0}
        factory = get_session_factory()

        for item in scraped:
            if stats["new"] + stats["changed"] >= MAX_NEW_PER_CYCLE:
                log.warning("monitor.cycle_cap_reached", source=source)
                break
            try:
                async with factory() as session:
                    detector = ChangeDetector(session)
                    known = await detector.is_known_url(item.pdf_url)

                    # Cheap skip: URL known — only re-download to confirm hash
                    # for sources where in-place updates are common (MDs).
                    if known and source != "master_directions":
                        stats["skipped"] += 1
                        continue

                    pdf_bytes = self.scraper.download_pdf(item.pdf_url)
                    content_hash = sha256_bytes(pdf_bytes)

                    if known and known.content_hash_sha256 == content_hash:
                        stats["skipped"] += 1
                        continue
                    if not known and await detector.is_known_hash(content_hash):
                        stats["skipped"] += 1
                        continue

                    path = self._save_pdf(item.title, item.pdf_url, pdf_bytes)
                    doc = await self.documents.register_document(
                        str(path),
                        original_filename=item.title,
                        tags={"source": f"rbi_{source}", "rbi_url": item.pdf_url},
                    )
                    await detector.record(
                        source=source, url=item.pdf_url, title=item.title,
                        content_hash=content_hash, registered_document_id=doc.id,
                    )
                    await session.commit()

                # Queue ingestion outside the session
                from app.celery_app import ingest_document_task
                ingest_document_task.delay(str(doc.id))

                stats["changed" if known else "new"] += 1
                log.info("monitor.queued", url=item.pdf_url, doc_id=str(doc.id))
            except Exception as exc:
                log.error("monitor.item_failed", url=item.pdf_url, error=str(exc)[:300])

        log.info("monitor.cycle_done", **stats)
        return stats

    def _save_pdf(self, title: str, url: str, data: bytes) -> Path:
        out_dir = Path(get_settings().raw_pdf_dir) / "rbi"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / _safe_filename(title, url)
        if path.exists():  # avoid clobbering distinct docs with same title
            path = path.with_name(f"{path.stem}_{sha256_bytes(data)[:8]}{path.suffix}")
        path.write_bytes(data)
        return path
