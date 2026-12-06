"""SHA256-based change detection over the rbi_document_index table."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import structlog
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import RBIDocumentIndex

log = structlog.get_logger(__name__)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ChangeDetector:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def is_known_url(self, url: str) -> RBIDocumentIndex | None:
        res = await self.session.execute(
            select(RBIDocumentIndex).where(RBIDocumentIndex.rbi_url == url)
        )
        return res.scalar_one_or_none()

    async def is_known_hash(self, content_hash: str) -> bool:
        res = await self.session.execute(
            select(RBIDocumentIndex.id).where(
                RBIDocumentIndex.content_hash_sha256 == content_hash
            )
        )
        return res.scalar_one_or_none() is not None

    async def record(
        self,
        *,
        source: str,
        url: str,
        title: str,
        content_hash: str,
        registered_document_id=None,
    ) -> RBIDocumentIndex:
        existing = await self.is_known_url(url)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if existing:
            changed = existing.content_hash_sha256 != content_hash
            existing.content_hash_sha256 = content_hash
            existing.downloaded_at = now
            if registered_document_id:
                existing.registered_document_id = registered_document_id
            log.info("change_detector.updated", url=url, changed=changed)
            return existing
        row = RBIDocumentIndex(
            source=source,
            rbi_url=url,
            document_title=title,
            downloaded_at=now,
            content_hash_sha256=content_hash,
            registered_document_id=registered_document_id,
        )
        self.session.add(row)
        await self.session.flush()
        log.info("change_detector.new", url=url, source=source)
        return row
