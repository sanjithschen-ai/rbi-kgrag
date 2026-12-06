"""Unit tests for the RBI obligation registry."""
from app.services.rbi_obligations import REGISTRY, Severity, obligations_for


def test_registry_has_starter_set():
    assert len(REGISTRY) >= 13
    assert "KYC-001" in REGISTRY
    assert "AML-001" in REGISTRY


def test_obligation_ids_match_keys():
    for key, ob in REGISTRY.items():
        assert ob.obligation_id == key


def test_every_obligation_is_complete():
    for ob in REGISTRY.values():
        assert ob.text.strip()
        assert ob.circular_reference.strip()
        assert isinstance(ob.severity, Severity)
        assert ob.regulation_code.startswith("RBI-")


def test_related_obligations_resolve():
    """Cross-references must point at real registry entries."""
    for ob in REGISTRY.values():
        for rel in ob.related_obligations:
            assert rel in REGISTRY, f"{ob.obligation_id} references unknown {rel}"


def test_obligations_for_filters_by_code():
    kyc = obligations_for(["RBI-KYC"])
    assert kyc
    assert all(o.regulation_code == "RBI-KYC" for o in kyc)
    combined = obligations_for(["RBI-KYC", "RBI-AML"])
    assert len(combined) > len(kyc)
    assert obligations_for(["RBI-NONEXISTENT"]) == []
