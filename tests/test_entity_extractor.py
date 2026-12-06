"""Tests for lightweight (non-spaCy) parts of the entity extractor.

Full NLP extraction needs en_core_web_lg and runs inside the worker image;
these tests exercise the regex/keyword sweeps that work without it.
"""
from app.services.entity_extractor import RBI_REGULATION_CODES, EntityExtractor


def test_regulation_code_list_complete():
    assert len(RBI_REGULATION_CODES) == 22
    assert len(set(RBI_REGULATION_CODES)) == 22, "codes must be unique"
    assert all(code.startswith("RBI-") for code in RBI_REGULATION_CODES)


def test_detect_regulation_codes_keyword_hit():
    extractor = EntityExtractor()
    text = (
        "This Master Direction consolidates KYC norms. Regulated entities must "
        "perform customer due diligence and report suspicious transactions to "
        "FIU-IND under anti-money laundering obligations."
    )
    codes = extractor.detect_regulation_codes(text)
    assert "RBI-KYC" in codes
    assert "RBI-AML" in codes


def test_detect_regulation_codes_no_false_positive_on_unrelated_text():
    extractor = EntityExtractor()
    codes = extractor.detect_regulation_codes("The weather in Chennai is humid today.")
    assert codes == []