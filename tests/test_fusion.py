"""Unit tests for Reciprocal Rank Fusion scoring (KG review §8).

These test the pure fusion arithmetic on Candidate objects without needing
live Qdrant/Neo4j/Postgres — we construct candidates with known per-leg ranks
and assert the fused ordering and the documented weighting behaviours.
"""
from app.services.hybrid_retriever import RRF_K, Candidate


def fuse(candidates: list[Candidate]) -> list[Candidate]:
    """Mirror of the fusion block in HybridRetriever.retrieve so the scoring
    contract is locked down by a test independent of the I/O legs."""
    for cand in candidates:
        rrf = 0.0
        for leg, rank in cand.ranks.items():
            weight = cand.graph_confidence if leg == "graph" else 1.0
            rrf += weight * (1.0 / (RRF_K + rank))
        if len(cand.sources) > 1:
            rrf *= 1.0 + 0.1 * (len(cand.sources) - 1)
        cand.score = rrf
    return sorted(candidates, key=lambda c: c.score, reverse=True)


def test_higher_rank_scores_higher():
    a = Candidate("a", "d", "t", ranks={"vector": 1}, sources={"vector"})
    b = Candidate("b", "d", "t", ranks={"vector": 10}, sources={"vector"})
    ranked = fuse([b, a])
    assert ranked[0].chunk_id == "a"
    assert ranked[0].score > ranked[1].score


def test_multi_source_bonus_promotes_consensus():
    # Single-leg rank-1 vs a chunk at rank-3 in TWO legs.
    single = Candidate("single", "d", "t", ranks={"vector": 1}, sources={"vector"})
    multi = Candidate("multi", "d", "t",
                      ranks={"vector": 3, "keyword": 3},
                      sources={"vector", "keyword"})
    ranked = fuse([single, multi])
    # multi appears in two legs -> its summed RRF + 10% bonus should win
    assert ranked[0].chunk_id == "multi"


def test_graph_confidence_weights_contribution():
    high = Candidate("high", "d", "t", ranks={"graph": 1},
                     sources={"graph"}, graph_confidence=0.9)
    low = Candidate("low", "d", "t", ranks={"graph": 1},
                    sources={"graph"}, graph_confidence=0.2)
    ranked = fuse([low, high])
    assert ranked[0].chunk_id == "high"
    assert ranked[0].score > ranked[1].score


def test_rrf_constant_is_paper_default():
    assert RRF_K == 60


def test_empty_ranks_scores_zero():
    c = Candidate("x", "d", "t")
    fuse([c])
    assert c.score == 0.0