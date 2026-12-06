"""Unit tests for entity resolution (KG best-practice review §12)."""
from app.services.entity_resolver import (
    ALIAS_TO_CANONICAL,
    EntityResolver,
    normalize_surface,
)


def test_normalize_strips_articles_and_case():
    assert normalize_surface("The Reserve Bank") == "reserve bank"
    assert normalize_surface("  RBI  ") == "rbi"
    assert normalize_surface("An Audit Committee.") == "audit committee"


def test_alias_collapse_rbi_variants():
    r = EntityResolver()
    canon_ids = {
        r.resolve(s, "ORGANIZATION").canonical_id
        for s in ["RBI", "Reserve Bank of India", "the Reserve Bank", "the Bank"]
    }
    # All four surface forms must resolve to a single canonical id
    assert len(canon_ids) == 1
    assert next(iter(canon_ids)) == "ORGANIZATION:reserve_bank_of_india"


def test_alias_collapse_nbfc_variants():
    r = EntityResolver()
    a = r.resolve("NBFC", "REGULATED_ENTITY")
    b = r.resolve("non-banking financial company", "REGULATED_ENTITY")
    c = r.resolve("NBFCs", "REGULATED_ENTITY")
    assert a.canonical_id == b.canonical_id == c.canonical_id
    assert a.canonical_name == "Non-Banking Financial Company"
    assert a.resolution_method == "alias"


def test_canonical_id_is_type_scoped():
    """Same surface text under different entity types must NOT collapse."""
    r = EntityResolver()
    org = r.resolve("KYC", "DIRECTIVE")
    other = r.resolve("KYC", "FRAMEWORK")
    assert org.canonical_id != other.canonical_id
    assert org.canonical_id.startswith("DIRECTIVE:")
    assert other.canonical_id.startswith("FRAMEWORK:")


def test_fuzzy_layer_merges_near_duplicates():
    r = EntityResolver(fuzzy_threshold=0.85)
    known = {"ORGANIZATION": {"National Housing Bank"}}
    # Slight variant should fuzzy-match the known canonical
    res = r.resolve("National Housing  Bank", "ORGANIZATION", known)
    assert res.canonical_name == "National Housing Bank"
    assert res.resolution_method in ("fuzzy", "alias", "normalized")


def test_fuzzy_layer_does_not_merge_distinct_entities():
    r = EntityResolver(fuzzy_threshold=0.92)
    known = {"ORGANIZATION": {"State Bank of India"}}
    res = r.resolve("Bank of Baroda", "ORGANIZATION", known)
    # Distinct banks must remain distinct
    assert res.canonical_name != "State Bank of India"


def test_generic_bare_nouns_flagged():
    r = EntityResolver()
    assert r.resolve("the company", "ORGANIZATION").is_generic
    assert r.resolve("Committee", "ORGANIZATION").is_generic
    assert not r.resolve("Reserve Bank of India", "ORGANIZATION").is_generic


def test_resolution_is_idempotent():
    r = EntityResolver()
    a = r.resolve("the Reserve Bank", "ORGANIZATION")
    b = r.resolve("the Reserve Bank", "ORGANIZATION")
    assert a.canonical_id == b.canonical_id
    assert a.canonical_name == b.canonical_name


def test_unknown_entity_falls_back_to_normalized():
    r = EntityResolver()
    res = r.resolve("Some Niche Authority", "ORGANIZATION")
    assert res.resolution_method in ("normalized", "identity")
    assert res.canonical_id == "ORGANIZATION:some_niche_authority"


def test_alias_dictionary_values_are_consistent():
    """Every alias must map to a value that itself normalizes consistently."""
    r = EntityResolver()
    for canonical in set(ALIAS_TO_CANONICAL.values()):
        # resolving the canonical name itself should return that same name
        res = r.resolve(canonical, "ORGANIZATION")
        assert res.canonical_name == canonical or res.resolution_method == "alias"