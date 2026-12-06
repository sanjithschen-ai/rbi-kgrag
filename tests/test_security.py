"""Unit tests for JWT creation/validation (no Redis needed)."""
import pytest
from fastapi import HTTPException

from app.auth.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


def test_access_token_roundtrip():
    token = create_access_token("admin", ["admin"])
    payload = decode_token(token, expected_type="access")
    assert payload["sub"] == "admin"
    assert payload["roles"] == ["admin"]
    assert payload["type"] == "access"
    assert "jti" in payload and "exp" in payload


def test_refresh_token_preserves_roles():
    """Regression: refresh tokens must carry roles so /auth/refresh can
    mint a new access token without losing authorization context."""
    token = create_refresh_token("compliance_officer", ["compliance"])
    payload = decode_token(token, expected_type="refresh")
    assert payload["roles"] == ["compliance"]


def test_wrong_token_type_rejected():
    token = create_refresh_token("admin", ["admin"])
    with pytest.raises(HTTPException):
        decode_token(token, expected_type="access")


def test_tampered_token_rejected():
    token = create_access_token("viewer", ["viewer"])
    with pytest.raises(HTTPException):
        decode_token(token[:-2] + "xx", expected_type="access")


def test_unique_jti_per_token():
    a = decode_token(create_access_token("u", ["viewer"]), expected_type="access")
    b = decode_token(create_access_token("u", ["viewer"]), expected_type="access")
    assert a["jti"] != b["jti"]


def test_password_hash_roundtrip():
    hashed = hash_password("s3cret!")
    assert hashed != "s3cret!"
    assert verify_password("s3cret!", hashed)
    assert not verify_password("wrong", hashed)
