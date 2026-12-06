"""PDF text extraction.

Primary: pymupdf4llm — fast, layout-aware markdown with heading structure
(parent-child chunking keys parent boundaries off those markdown headings).
Per-page output preserves page numbers. Fallback: Tesseract/EasyOCR for
scanned PDFs (PyMuPDF has no OCR and returns empty text on image-only pages).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import structlog

from app.config import get_settings

log = structlog.get_logger(__name__)


class PdfExtractionError(Exception):
    """Permanent failure — corrupt/unsupported file. Callers mark FAILED, no retry."""


@dataclass
class ExtractionResult:
    pages: list[str]                 # markdown text per page (index 0 = page 1)
    doc_type: str                    # pdf_native | pdf_scanned
    title: str | None = None
    author: str | None = None
    page_count: int = 0
    word_count: int = 0
    is_markdown: bool = False        # True when pages carry markdown headings/tables
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return "\n\n".join(self.pages)


class PDFExtractor:
    def extract(self, file_path: str | Path) -> ExtractionResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {path}")

        native: ExtractionResult | None = None
        native_error: Exception | None = None
        try:
            native = self._extract_pymupdf4llm(path)
        except Exception as exc:  # noqa: BLE001
            native_error = exc
            log.warning("pdf.native_parse_failed_trying_ocr", path=str(path),
                        error=str(exc)[:200])

        if native is not None:
            density = self._text_density(native.pages)
            log.info("pdf.extracted_native", path=str(path),
                     pages=native.page_count, density=round(density, 4))
            if density >= get_settings().ocr_density_threshold:
                return native
            log.info("pdf.low_density_switching_to_ocr", path=str(path))
            try:
                ocr = self._extract_ocr(path)
                ocr.title, ocr.author = native.title, native.author
                return ocr
            except Exception as exc:  # noqa: BLE001
                log.warning("pdf.ocr_failed_using_native", error=str(exc))
                return native

        try:
            ocr = self._extract_ocr(path)
            log.info("pdf.recovered_via_ocr", path=str(path), pages=ocr.page_count)
            return ocr
        except Exception as ocr_exc:  # noqa: BLE001
            raise PdfExtractionError(
                f"native parse and OCR both failed for {path.name}: "
                f"native={native_error!r}, ocr={ocr_exc!r}"
            ) from ocr_exc

    # ----------------------------------------------------- native (markdown)
    def _extract_pymupdf4llm(self, path: Path) -> ExtractionResult:
        """Markdown per page via pymupdf4llm. Falls back to plain PyMuPDF
        (fitz) text if pymupdf4llm isn't installed, then to pypdf."""
        title = author = None
        try:
            import pymupdf  # fitz
            with pymupdf.open(str(path)) as doc:
                meta = doc.metadata or {}
                title = meta.get("title") or None
                author = meta.get("author") or None
                page_count = doc.page_count
        except Exception:
            page_count = 0

        try:
            import pymupdf4llm
            # page_chunks=True → one dict per page with 'text' (markdown) + 'metadata'
            page_data = pymupdf4llm.to_markdown(str(path), page_chunks=True)
            pages = [(p.get("text") or "") for p in page_data]
            is_markdown = True
        except ImportError:
            pages, is_markdown = self._extract_fitz_plain(path)
        text = "\n".join(pages)
        return ExtractionResult(
            pages=pages,
            doc_type="pdf_native",
            title=title,
            author=author,
            page_count=page_count or len(pages),
            word_count=len(text.split()),
            is_markdown=is_markdown,
        )

    def _extract_fitz_plain(self, path: Path) -> tuple[list[str], bool]:
        try:
            import pymupdf  # fitz
            with pymupdf.open(str(path)) as doc:
                return [page.get_text("text") or "" for page in doc], False
        except Exception:
            from pypdf import PdfReader  # last-resort fallback
            reader = PdfReader(str(path))
            out = []
            for page in reader.pages:
                try:
                    out.append(page.extract_text() or "")
                except Exception:
                    out.append("")
            return out, False

    # ---------------------------------------------------------------- OCR
    _easyocr_reader = None
    _easyocr_unavailable = False

    @classmethod
    def _get_easyocr_reader(cls):
        if not cls._easyocr_enabled() or cls._easyocr_unavailable:
            return None
        if cls._easyocr_reader is None:
            try:
                import easyocr
                import torch
                use_gpu = torch.cuda.is_available()
                cls._easyocr_reader = easyocr.Reader(["en"], gpu=use_gpu)
                log.info("ocr.easyocr_ready", gpu=use_gpu)
            except Exception as exc:  # noqa: BLE001
                cls._easyocr_unavailable = True
                log.warning("ocr.easyocr_unavailable_falling_back_to_tesseract",
                            error=str(exc)[:200])
                return None
        return cls._easyocr_reader

    @staticmethod
    def _easyocr_enabled() -> bool:
        import os
        return os.getenv("KGRAG_USE_EASYOCR", "0").lower() in ("1", "true", "yes")

    def _extract_ocr(self, path: Path) -> ExtractionResult:
        from pdf2image import convert_from_path
        images = convert_from_path(str(path), dpi=200)
        reader = self._get_easyocr_reader()
        if reader is not None:
            import numpy as np
            pages = ["\n".join(reader.readtext(np.array(img), detail=0, paragraph=True))
                     for img in images]
            engine = "easyocr"
        else:
            import pytesseract
            pages = [pytesseract.image_to_string(img) for img in images]
            engine = "tesseract"
        text = "\n".join(pages)
        log.info("ocr.extracted", engine=engine, pages=len(pages), chars=len(text))
        return ExtractionResult(
            pages=pages, doc_type="pdf_scanned",
            page_count=len(pages), word_count=len(text.split()), is_markdown=False,
        )

    @staticmethod
    def _text_density(pages: list[str]) -> float:
        if not pages:
            return 0.0
        avg_chars = sum(len(p.strip()) for p in pages) / len(pages)
        return min(avg_chars / 1500.0, 1.0)