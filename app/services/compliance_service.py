"""Compliance gap analysis.

For each obligation in the registry (per requested regulation codes), probe
the ingested corpus for evidence via the hybrid retriever. Score-based status:
  >= 0.55 reranked relevance → implemented
  0.35–0.55 → partial
  < 0.35 or no hits → gap
"""
from __future__ import annotations

from datetime import datetime, timezone

import structlog
from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas import GapReport, ObligationFinding
from app.services.hybrid_retriever import HybridRetriever
from app.services.rbi_obligations import Obligation, obligations_for
from app.services.reranker import Reranker

log = structlog.get_logger(__name__)

IMPLEMENTED_THRESHOLD = 0.55
PARTIAL_THRESHOLD = 0.35


class ComplianceService:
    def __init__(self):
        self.retriever = HybridRetriever()
        self.reranker = Reranker()

    async def gap_report(
        self,
        session: AsyncSession,
        regulation_codes: list[str],
        doc_ids: list | None = None,
    ) -> GapReport:
        obligations = obligations_for(regulation_codes)
        findings: list[ObligationFinding] = []

        for ob in obligations:
            finding = await self._evaluate(session, ob, doc_ids)
            findings.append(finding)

        implemented = sum(1 for f in findings if f.status == "implemented")
        partial = sum(1 for f in findings if f.status == "partial")
        gaps = sum(1 for f in findings if f.status == "gap")
        log.info("compliance.report", regs=regulation_codes,
                 total=len(findings), implemented=implemented, gaps=gaps)

        return GapReport(
            regulation_codes=regulation_codes,
            generated_at=datetime.now(timezone.utc),
            total_obligations=len(findings),
            implemented=implemented,
            gaps=gaps,
            partial=partial,
            findings=findings,
        )

    async def _evaluate(self, session: AsyncSession, ob: Obligation, doc_ids) -> ObligationFinding:
        probe = ob.sample_query or ob.text[:200]
        try:
            candidates, _ = await self.retriever.retrieve(
                session, probe,
                regulation_codes=[ob.regulation_code],
                use_graph=False,
            )
            if doc_ids:
                wanted = {str(d) for d in doc_ids}
                candidates = [c for c in candidates if c.document_id in wanted]
            top = self.reranker.rerank(probe, candidates, top_k=3)
        except Exception as exc:
            log.warning("compliance.probe_failed", obligation=ob.obligation_id, error=str(exc)[:200])
            top = []

        best = top[0].score if top else 0.0
        if best >= IMPLEMENTED_THRESHOLD:
            status, narrative = "implemented", None
        elif best >= PARTIAL_THRESHOLD:
            status = "partial"
            narrative = (
                f"Partial evidence found for '{ob.text[:120]}…' — strongest match scored "
                f"{best:.2f}. Review the cited chunks and confirm full coverage."
            )
        else:
            status = "gap"
            narrative = (
                f"No sufficient evidence located for obligation {ob.obligation_id} "
                f"({ob.circular_reference}). Severity {ob.severity.value}: this should be "
                f"prioritised{' immediately' if ob.severity.value == 'CRITICAL' else ''}."
            )

        return ObligationFinding(
            obligation_id=ob.obligation_id,
            regulation_code=ob.regulation_code,
            obligation_text=ob.text,
            severity=ob.severity.value,
            status=status,
            confidence=round(min(max(best, 0.0), 1.0), 3),
            evidence_chunk_ids=[c.chunk_id for c in top],
            gap_narrative=narrative,
        )
