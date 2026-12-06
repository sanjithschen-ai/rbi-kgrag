"""API-level tests via TestClient.

These run without any live datastores: Redis-backed revocation degrades
gracefully (best-effort), and protected endpoints are rejected at the auth
gate before any database work happens.
"""
import jwt as pyjwt
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def login(client, username, password):
    r = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert r.status_code == 200, r.text
    return r.json()


def test_root_and_openapi(client):
    assert client.get("/").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    for route in ("/api/v1/auth/login", "/api/v1/documents/upload",
                  "/api/v1/queries", "/api/v1/compliance/gap-report", "/api/v1/health"):
        assert route in paths


def test_login_returns_token_pair(client):
    pair = login(client, "admin", "admin123")
    assert {"access_token", "refresh_token", "token_type"} <= set(pair)


def test_bad_credentials_rejected(client):
    r = client.post("/api/v1/auth/login", json={"username": "admin", "password": "nope"})
    assert r.status_code == 401


def test_refresh_rotates_and_preserves_roles(client):
    pair = login(client, "compliance_officer", "compliance123")
    r = client.post("/api/v1/auth/refresh", json={"refresh_token": pair["refresh_token"]})
    assert r.status_code == 200, r.text
    new_pair = r.json()
    assert new_pair["refresh_token"] != pair["refresh_token"], "refresh token must rotate"
    claims = pyjwt.decode(new_pair["access_token"], options={"verify_signature": False})
    assert claims["roles"] == ["compliance", "viewer"], "roles must be preserved verbatim"


def test_logout_returns_no_content(client):
    pair = login(client, "viewer", "viewer123")
    r = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {pair['access_token']}"},
    )
    assert r.status_code in (200, 204)


def test_anonymous_upload_rejected(client):
    assert client.post("/api/v1/documents/upload").status_code == 401


def test_viewer_role_cannot_upload(client):
    pair = login(client, "viewer", "viewer123")
    r = client.post(
        "/api/v1/documents/upload",
        headers={"Authorization": f"Bearer {pair['access_token']}"},
    )
    assert r.status_code == 403
