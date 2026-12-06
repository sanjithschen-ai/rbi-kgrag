"""Tests for PDF extraction resilience (native parse failure -> OCR fallback
-> permanent error), motivated by a real corrupt RBI PDF that crashed PyPDF2
with 'negative seek value -1'."""
from unittest.mock import patch

import pytest

from app.services.pdf_extractor import ExtractionResult, PdfExtractionError, PDFExtractor


def _result(pages, doc_type="pdf_native"):
    return ExtractionResult(pages=pages, doc_type=doc_type, page_count=len(pages),
                            word_count=sum(len(p.split()) for p in pages))


def test_native_success_returns_native(tmp_path):
    pdf = tmp_path / "ok.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    ex = PDFExtractor()
    dense = _result(["x" * 2000, "y" * 2000])  # high density
    with patch.object(PDFExtractor, "_extract_native", return_value=dense):
        out = ex.extract(pdf)
    assert out.doc_type == "pdf_native"
    assert out.page_count == 2


def test_native_parse_failure_falls_back_to_ocr(tmp_path):
    """The real bug: native parse raises (corrupt xref). Must recover via OCR."""
    pdf = tmp_path / "corrupt.pdf"
    pdf.write_bytes(b"%PDF-1.4 corrupt")
    ex = PDFExtractor()
    ocr = _result(["recovered text"], doc_type="pdf_scanned")
    with patch.object(PDFExtractor, "_extract_native",
                      side_effect=ValueError("negative seek value -1")), \
         patch.object(PDFExtractor, "_extract_ocr", return_value=ocr):
        out = ex.extract(pdf)
    assert out.doc_type == "pdf_scanned"
    assert "recovered" in out.full_text


def test_both_methods_fail_raises_permanent(tmp_path):
    pdf = tmp_path / "dead.pdf"
    pdf.write_bytes(b"not a pdf")
    ex = PDFExtractor()
    with patch.object(PDFExtractor, "_extract_native",
                      side_effect=ValueError("negative seek value -1")), \
         patch.object(PDFExtractor, "_extract_ocr",
                      side_effect=RuntimeError("poppler missing")), pytest.raises(PdfExtractionError) as ei:
        ex.extract(pdf)
    # error message names the file and both underlying causes
    assert "dead.pdf" in str(ei.value)
    assert "native=" in str(ei.value) and "ocr=" in str(ei.value)


def test_low_density_native_triggers_ocr(tmp_path):
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    ex = PDFExtractor()
    sparse = _result(["", " "])  # ~0 density -> below threshold
    ocr = _result(["ocr text here"], doc_type="pdf_scanned")
    with patch.object(PDFExtractor, "_extract_native", return_value=sparse), \
         patch.object(PDFExtractor, "_extract_ocr", return_value=ocr):
        out = ex.extract(pdf)
    assert out.doc_type == "pdf_scanned"


def test_missing_file_raises_filenotfound(tmp_path):
    ex = PDFExtractor()
    with pytest.raises(FileNotFoundError):
        ex.extract(tmp_path / "nope.pdf")


def test_ocr_failure_on_low_density_keeps_native(tmp_path):
    """Low density + OCR stack unavailable -> degrade to the native text we
    have rather than failing the whole document."""
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    ex = PDFExtractor()
    sparse = _result(["a little text"])
    with patch.object(PDFExtractor, "_extract_native", return_value=sparse), \
         patch.object(PDFExtractor, "_extract_ocr", side_effect=RuntimeError("no poppler")):
        out = ex.extract(pdf)
    assert out.doc_type == "pdf_native"


# --- OCR engine selection: EasyOCR primary, Tesseract fallback -------------

def _fake_images(n=1):
    # convert_from_path returns PIL images; np.array() is called on them only
    # in the EasyOCR path. Plain objects suffice for the Tesseract path.
    class _Img:
        pass
    return [_Img() for _ in range(n)]


def test_ocr_uses_easyocr_when_available(tmp_path, monkeypatch):
    PDFExtractor._easyocr_reader = None
    PDFExtractor._easyocr_unavailable = False
    monkeypatch.setenv("KGRAG_USE_EASYOCR", "1")  # opt in (off by default)
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    class FakeReader:
        def readtext(self, arr, detail=0, paragraph=True):
            return ["easyocr line one", "easyocr line two"]

    monkeypatch.setattr(PDFExtractor, "_get_easyocr_reader",
                        classmethod(lambda cls: FakeReader()))
    monkeypatch.setitem(__import__("sys").modules, "numpy",
                        type("np", (), {"array": staticmethod(lambda x: x)}))
    with patch("pdf2image.convert_from_path", return_value=_fake_images(2)):
        out = PDFExtractor()._extract_ocr(pdf)
    assert out.doc_type == "pdf_scanned"
    assert "easyocr line one" in out.full_text
    assert out.page_count == 2


def test_easyocr_disabled_by_default(tmp_path, monkeypatch):
    """Without the opt-in env flag, EasyOCR is never attempted."""
    PDFExtractor._easyocr_reader = None
    PDFExtractor._easyocr_unavailable = False
    monkeypatch.delenv("KGRAG_USE_EASYOCR", raising=False)
    assert PDFExtractor._get_easyocr_reader() is None


def test_ocr_falls_back_to_tesseract(tmp_path, monkeypatch):
    """EasyOCR unavailable -> Tesseract is used."""
    PDFExtractor._easyocr_reader = None
    PDFExtractor._easyocr_unavailable = True  # simulate easyocr not installed
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    fake_tess = type("t", (), {"image_to_string": staticmethod(lambda img: "tesseract text")})
    monkeypatch.setitem(__import__("sys").modules, "pytesseract", fake_tess)
    with patch("pdf2image.convert_from_path", return_value=_fake_images(1)):
        out = PDFExtractor()._extract_ocr(pdf)
    assert "tesseract text" in out.full_text
    PDFExtractor._easyocr_unavailable = False  # reset shared state


def test_easyocr_reader_cached_and_degrades(monkeypatch):
    """If easyocr import fails, reader is marked unavailable (no repeat attempts)."""
    PDFExtractor._easyocr_reader = None
    PDFExtractor._easyocr_unavailable = False
    monkeypatch.setenv("KGRAG_USE_EASYOCR", "1")  # opt in so import is attempted
    # Force the import inside _get_easyocr_reader to fail
    import builtins
    real_import = builtins.__import__

    def boom(name, *a, **k):
        if name == "easyocr":
            raise ImportError("easyocr not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", boom)
    assert PDFExtractor._get_easyocr_reader() is None
    assert PDFExtractor._easyocr_unavailable is True
    PDFExtractor._easyocr_unavailable = False  # reset shared state