"""Parent-child ('small-to-big') chunking.

Parents  = heading-bounded sections (the LLM context unit; NOT embedded),
           sub-split when they exceed parent_max_tokens.
Children = sentence windows inside a parent (the embedded retrieval unit),
           with child_overlap_sentences carried between adjacent children.

Markdown headings (from pymupdf4llm) drive parent boundaries; a regulatory
heading regex is the fallback for OCR/plain text. Table runs (markdown '|'
rows) are kept atomic so the LLM sees whole tables.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)

MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
REG_HEADING_RE = re.compile(
    r"^\s*(?:(?:CHAPTER|PART|SECTION|ANNEX|APPENDIX|SCHEDULE)\s+[IVX0-9A-Z]+[.:)\-]?\s*.{0,120}"
    r"|\d+(?:\.\d+)*\s+[A-Z][^\n]{3,120})\s*$",
    re.IGNORECASE,
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+(?=[A-Z0-9(])")


def _tok(s: str) -> int:
    return max(len(s.split()), 1)


@dataclass
class ChildChunk:
    text: str
    child_index: int          # global, document-wide
    parent_index: int         # global, document-wide
    page_numbers: list[int]
    token_count: int
    start_char: int
    end_char: int


@dataclass
class ParentChunk:
    text: str
    parent_index: int
    section_title: str | None
    section_level: int
    page_numbers: list[int]
    token_count: int
    start_char: int
    end_char: int
    children: list[ChildChunk] = field(default_factory=list)


@dataclass
class _Unit:
    """An atomic block: one sentence, or one whole table."""
    text: str
    page: int
    start: int
    end: int
    is_table: bool = False


class ParentChildChunker:
    def chunk(self, pages: list[str], is_markdown: bool = False) -> list[ParentChunk]:
        s = get_settings()
        sections = self._sections(pages, is_markdown)
        parents: list[ParentChunk] = []
        child_idx = 0

        for title, level, units in sections:
            # 1) Split a section's units into one-or-more parents by token budget.
            for p_units in self._pack_parents(units, s.parent_max_tokens):
                p_text = self._join(p_units)
                parent = ParentChunk(
                    text=p_text,
                    parent_index=len(parents),
                    section_title=title,
                    section_level=level,
                    page_numbers=self._pages(p_units),
                    token_count=_tok(p_text),
                    start_char=p_units[0].start,
                    end_char=p_units[-1].end,
                )
                # 2) Build children inside this parent.
                for c_units in self._pack_children(
                    p_units, s.child_target_tokens, s.child_max_tokens,
                    s.child_overlap_sentences,
                ):
                    c_text = self._join(c_units)
                    parent.children.append(ChildChunk(
                        text=c_text,
                        child_index=child_idx,
                        parent_index=parent.parent_index,
                        page_numbers=self._pages(c_units),
                        token_count=_tok(c_text),
                        start_char=c_units[0].start,
                        end_char=c_units[-1].end,
                    ))
                    child_idx += 1
                parents.append(parent)

        parents = self._merge_small_parents(parents, s.parent_min_tokens)
        log.info("chunker.done", parents=len(parents),
                 children=sum(len(p.children) for p in parents))
        return parents

    # ----------------------------------------------------------- sectioning
    def _sections(self, pages: list[str], is_markdown: bool):
        """Yield (title, level, [units]) per heading-bounded section."""
        sections: list[tuple[str | None, int, list[_Unit]]] = []
        cur_title: str | None = None
        cur_level = 0
        cur: list[_Unit] = []
        offset = 0

        def push():
            if cur:
                sections.append((cur_title, cur_level, list(cur)))

        for page_no, page_text in enumerate(pages, start=1):
            lines = (page_text or "").split("\n")
            i = 0
            while i < len(lines):
                line = lines[i]
                stripped = line.strip()
                if not stripped:
                    i += 1
                    continue

                md = MD_HEADING_RE.match(line) if is_markdown else None
                reg = None if md else REG_HEADING_RE.match(stripped)
                if md or reg:
                    push()
                    cur = []
                    if md:
                        cur_level = len(md.group(1))
                        cur_title = md.group(2).strip()[:512]
                    else:
                        cur_title = stripped[:512]
                        cur_level = 1 if re.match(r"^\s*(CHAPTER|PART)", stripped, re.I) else 2
                    i += 1
                    continue

                # Table run: consecutive '|' lines kept as one atomic unit.
                if stripped.startswith("|"):
                    block = []
                    while i < len(lines) and lines[i].strip().startswith("|"):
                        block.append(lines[i])
                        i += 1
                    t = "\n".join(block).strip()
                    if t:
                        start = offset
                        offset += len(t) + 1
                        cur.append(_Unit(t, page_no, start, offset, is_table=True))
                    continue

                # Plain paragraph line(s) → sentences.
                for sent in SENT_SPLIT_RE.split(stripped):
                    st = sent.strip()
                    if len(st) < 3:
                        continue
                    start = offset
                    offset += len(st) + 1
                    cur.append(_Unit(st, page_no, start, offset))
                i += 1
        push()
        return sections or [(None, 0, [])]

    # --------------------------------------------------------------- packers
    @staticmethod
    def _pack_parents(units: list[_Unit], max_tokens: int) -> list[list[_Unit]]:
        if not units:
            return []
        out, cur, toks = [], [], 0
        for u in units:
            ut = _tok(u.text)
            if cur and toks + ut > max_tokens:
                out.append(cur)
                cur, toks = [], 0
            cur.append(u)
            toks += ut
        if cur:
            out.append(cur)
        return out

    @staticmethod
    def _pack_children(units: list[_Unit], target: int, hard_max: int,
                       overlap: int) -> list[list[_Unit]]:
        if not units:
            return []
        out, cur, toks = [], [], 0
        for u in units:
            ut = _tok(u.text)
            # Oversized table → its own child, never split.
            if u.is_table and ut > hard_max:
                if cur:
                    out.append(cur); cur, toks = [], 0
                out.append([u])
                continue
            if cur and toks + ut > hard_max:
                out.append(cur)
                tail = cur[-overlap:] if overlap > 0 else []
                cur = list(tail)
                toks = sum(_tok(x.text) for x in cur)
            cur.append(u)
            toks += ut
            if toks >= target:
                out.append(cur)
                tail = cur[-overlap:] if overlap > 0 else []
                cur = list(tail)
                toks = sum(_tok(x.text) for x in cur)
        if cur and (not out or any(u not in out[-1] for u in cur)):
            out.append(cur)
        return out

    @staticmethod
    def _merge_small_parents(parents: list[ParentChunk], min_tokens: int) -> list[ParentChunk]:
        """Fold a runt parent into the previous one (re-homing its children)."""
        if not parents:
            return parents
        merged: list[ParentChunk] = []
        for p in parents:
            if merged and p.token_count < min_tokens:
                prev = merged[-1]
                prev.text = f"{prev.text}\n\n{p.text}"
                prev.token_count += p.token_count
                prev.page_numbers = sorted(set(prev.page_numbers) | set(p.page_numbers))
                prev.end_char = p.end_char
                for c in p.children:
                    c.parent_index = prev.parent_index
                prev.children.extend(p.children)
            else:
                merged.append(p)
        for new_i, p in enumerate(merged):
            for c in p.children:
                c.parent_index = new_i
            p.parent_index = new_i
        return merged

    # ---------------------------------------------------------------- utils
    @staticmethod
    def _join(units: list[_Unit]) -> str:
        return "\n".join(u.text for u in units).strip() if any(
            u.is_table for u in units) else " ".join(u.text for u in units).strip()

    @staticmethod
    def _pages(units: list[_Unit]) -> list[int]:
        return sorted({u.page for u in units})