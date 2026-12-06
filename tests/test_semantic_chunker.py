"""Unit tests for the semantic chunker using the lexical (no-embedder) path."""
from app.services.semantic_chunker import SemanticChunker


def make_pages() -> list[str]:
    kyc = (
        "1. Customer Due Diligence. "
        "Every regulated entity shall undertake customer due diligence at onboarding. "
        "The bank must verify identity using officially valid documents. "
        "Periodic KYC updation shall be carried out as per the risk category. "
    ) * 6
    npa = (
        "2. Asset Classification. "
        "An account is classified as NPA when interest remains overdue for ninety days. "
        "Provisioning requirements apply based on the classification bucket. "
        "SMA reporting to CRILC is mandatory for exposures above the threshold. "
    ) * 6
    return [kyc, npa]


def test_chunker_returns_chunks_with_pages():
    chunker = SemanticChunker(embedding_service=None)
    chunks = chunker.chunk(make_pages())
    assert chunks, "expected at least one chunk"
    for c in chunks:
        assert c.text.strip()
        assert c.page_numbers, "every chunk must track its source pages"
        assert min(c.page_numbers) >= 1
        assert max(c.page_numbers) <= 2


def test_chunk_indices_are_sequential():
    chunker = SemanticChunker(embedding_service=None)
    chunks = chunker.chunk(make_pages())
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_empty_input_yields_no_chunks():
    chunker = SemanticChunker(embedding_service=None)
    assert chunker.chunk([]) == []
    assert chunker.chunk(["", "   "]) == []
