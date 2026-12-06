"""Answer synthesis via Cloudflare Workers AI.

Takes the user's question plus the top reranked chunks and asks a Workers AI
chat model (Llama 3.1 8B by default) to write a grounded, cited answer. The
prompt constrains the model to the supplied context and to citing sources by
number, so answers stay faithful to the retrieved RBI text rather than the
model's parametric memory.

Design choices:
  * Stateless HTTP call to the Workers AI REST endpoint — no SDK, just httpx.
  * Sources are numbered [1], [2], … and the model is told to cite them; the
    caller already has the chunk list to resolve those numbers back to
    document + page.
  * Fully guarded: if credentials are missing or the API errors, returns a
    clear status instead of raising, so /queries/answer degrades to
    "retrieval worked, generation unavailable" rather than 500-ing.
"""
from __future__ import annotations

import httpx
import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)

SYSTEM_PROMPT = (
    "You are an RBI (Reserve Bank of India) regulatory compliance assistant. "
    "Answer the user's question thoroughly using ONLY the numbered source "
    "passages provided, citing sources inline as [1], [2], etc.\n\n"
    "Guidelines for a complete answer:\n"
    "- State the direct answer first, then explain the relevant conditions, "
    "thresholds, timelines, exceptions, and definitions found in the sources.\n"
    "- If the sources distinguish between categories (e.g. risk levels, "
    "institution types, customer types), lay out each one.\n"
    "- Quote specific figures, periods, and limits exactly as written.\n"
    "- If different sources agree, note that the requirement is consistent; if "
    "they differ, explain the difference.\n"
    "- If the passages do not fully answer the question, say what is covered "
    "and what is missing rather than guessing.\n"
    "Be precise and professional. Do not pad, but do not omit relevant detail "
    "that is present in the sources."
)


def _build_context(chunks: list[dict]) -> str:
    """Render numbered source passages for the prompt."""
    blocks = []
    for i, ch in enumerate(chunks, start=1):
        doc = ch.get("document_filename") or ch.get("document_id") or "unknown source"
        pages = ch.get("page_numbers") or []
        page_str = f", p. {pages[0]}" if len(pages) == 1 else (
            f", pp. {pages[0]}-{pages[-1]}" if pages else "")
        text = (ch.get("text") or "").strip()
        blocks.append(f"[{i}] ({doc}{page_str})\n{text}")
    return "\n\n".join(blocks)


class LLMService:
    async def synthesize(self, query: str, chunks: list[dict]) -> dict:
        """Generate a cited answer. Returns:
            {"answer": str, "model": str, "status": "ok"|"unavailable"|"no_context",
             "error": str|None}
        Never raises — callers can always return retrieval results alongside.
        """
        settings = get_settings()

        if not chunks:
            return {"answer": "", "model": settings.cf_model,
                    "status": "no_context", "error": "no retrieved passages to ground an answer"}

        if not settings.cf_account_id or not settings.cf_api_token:
            return {"answer": "", "model": settings.cf_model, "status": "unavailable",
                    "error": "Cloudflare credentials not configured (set CF_ACCOUNT_ID, CF_API_TOKEN)"}

        context_chunks = [
            c for c in chunks
            if not settings.answer_min_score or (c.get("score") or 0) >= settings.answer_min_score
        ] or chunks  # never starve the LLM of all context if every chunk is below the floor
        context = _build_context(context_chunks[: settings.answer_context_chunks])
        user_prompt = (
            f"Question: {query}\n\n"
            f"Source passages:\n{context}\n\n"
            f"Write a clear, accurate answer to the question using only these "
            f"passages, citing sources inline as [n]."
        )

        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{settings.cf_account_id}/ai/run/{settings.cf_model}"
        )
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": settings.answer_max_tokens,
            "temperature": settings.answer_temperature,
        }
        return await self._call(payload)

    async def _call(self, payload: dict) -> dict:
        """Shared Workers AI call. Returns {answer, model, status, error}."""
        settings = get_settings()
        url = (
            f"https://api.cloudflare.com/client/v4/accounts/"
            f"{settings.cf_account_id}/ai/run/{settings.cf_model}"
        )
        headers = {"Authorization": f"Bearer {settings.cf_api_token}"}
        try:
            async with httpx.AsyncClient(timeout=90) as client:
                resp = await client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            log.warning("llm.http_error", status=exc.response.status_code,
                        body=exc.response.text[:300])
            return {"answer": "", "model": settings.cf_model, "status": "unavailable",
                    "error": f"Workers AI returned {exc.response.status_code}"}
        except Exception as exc:  # noqa: BLE001
            log.warning("llm.request_failed", error=str(exc)[:200])
            return {"answer": "", "model": settings.cf_model, "status": "unavailable",
                    "error": str(exc)[:200]}

        answer = ""
        if isinstance(data, dict):
            result = data.get("result") or {}
            answer = (result.get("response") or "").strip() if isinstance(result, dict) else ""
        if not answer:
            return {"answer": "", "model": settings.cf_model, "status": "unavailable",
                    "error": "empty response from Workers AI"}
        log.info("llm.answer_generated", model=settings.cf_model, chars=len(answer))
        return {"answer": answer, "model": settings.cf_model, "status": "ok", "error": None}

    async def compare(self, query: str, groups: list[dict]) -> dict:
        """Synthesize a structured comparison across regulations.

        groups: [{"code": "RBI-NBFC", "chunks": [chunk dicts]}, ...]
        The model is told to compare the regulations point by point, citing as
        [CODE:n] so each claim is traceable to a specific regulation's passage.
        """
        settings = get_settings()
        non_empty = [g for g in groups if g.get("chunks")]
        if len(non_empty) < 2:
            return {"answer": "", "model": settings.cf_model, "status": "no_context",
                    "error": "need passages from at least two regulations to compare"}

        # build a labelled, per-regulation context block
        blocks = []
        for g in non_empty:
            code = g["code"]
            lines = []
            g_chunks = [
                c for c in g["chunks"]
                if not settings.answer_min_score or (c.get("score") or 0) >= settings.answer_min_score
            ] or g["chunks"]
            for i, ch in enumerate(g_chunks[: settings.answer_context_chunks], start=1):
                doc = ch.get("document_filename") or ch.get("document_id") or code
                pages = ch.get("page_numbers") or []
                ps = f", p. {pages[0]}" if len(pages) == 1 else (
                    f", pp. {pages[0]}-{pages[-1]}" if pages else "")
                lines.append(f"[{code}:{i}] ({doc}{ps})\n{(ch.get('text') or '').strip()}")
            blocks.append(f"=== {code} ===\n" + "\n\n".join(lines))
        context = "\n\n".join(blocks)

        codes = [g["code"] for g in non_empty]
        system = (
            "You are an RBI regulatory compliance assistant comparing how different "
            "RBI regulations treat a topic. Use ONLY the labelled source passages. "
            "Cite every factual claim as [CODE:n] (e.g. [RBI-NBFC:2]).\n\n"
            "CRITICAL FORMATTING RULES — follow exactly:\n"
            "- Do NOT use markdown. No asterisks, no hashes, no bullet dashes.\n"
            "- Output exactly four sections using these exact header lines:\n\n"
            "OVERVIEW\n"
            "One or two sentences describing what is being compared.\n\n"
            "SIMILARITIES\n"
            "List each shared requirement on its own numbered line: '1. ...' "
            "Include citations. If there are none, write 'None identified.'\n\n"
            "DIFFERENCES\n"
            "For each regulation, start a line with its code followed by a colon, "
            "then describe what it uniquely requires. One regulation per line. "
            "Example line format:\n"
            "RBI-KYC: Requires CDD at account opening [RBI-KYC:1]. Re-KYC every 2 years for high-risk customers [RBI-KYC:2].\n\n"
            "SUMMARY\n"
            "Two to four sentences summarising the key takeaway from the comparison.\n\n"
            "Do not add any other sections or prose outside these four headers."
        )
        user = (
            f"Comparison question: {query}\n\n"
            f"Regulations being compared: {', '.join(codes)}\n\n"
            f"Source passages by regulation:\n{context}\n\n"
            f"Write the structured comparison now. Remember: no markdown, use the "
            f"four section headers exactly as specified (OVERVIEW, SIMILARITIES, "
            f"DIFFERENCES, SUMMARY)."
        )
        payload = {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "max_tokens": settings.answer_max_tokens + 300,  # comparisons run longer
            "temperature": settings.answer_temperature,
        }
        return await self._call(payload)