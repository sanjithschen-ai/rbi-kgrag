"""Auth endpoints: /auth/login, /auth/logout, /auth/refresh.

Documented fixes live here:
* logout — blacklists both the presented access token and (optionally) the
  refresh token. Previously this endpoint returned 200 without touching Redis.
* refresh — copies ``roles`` from the validated refresh token into the new
  pair. Previously it re-issued tokens with a hardcoded ``["viewer"]`` role.
"""
from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials

from app.auth.security import (
    bearer_scheme,
    blacklist_token,
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    is_blacklisted,
    verify_password,
)
from app.schemas import LoginRequest, RefreshRequest, TokenPair

log = structlog.get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])

# Dev user store. Replace with a users table + admin UI in production.
_USERS: dict[str, dict] = {
    "admin": {"password_hash": hash_password("admin123"), "roles": ["admin"]},
    "compliance_officer": {"password_hash": hash_password("compliance123"), "roles": ["compliance", "viewer"]},
    "viewer": {"password_hash": hash_password("viewer123"), "roles": ["viewer"]},
}


@router.post("/login", response_model=TokenPair)
async def login(body: LoginRequest) -> TokenPair:
    user = _USERS.get(body.username)
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid credentials")
    roles = user["roles"]
    log.info("auth.login", username=body.username, roles=roles)
    return TokenPair(
        access_token=create_access_token(body.username, roles),
        refresh_token=create_refresh_token(body.username, roles),
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    body: RefreshRequest | None = None,
):
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    payload = decode_token(credentials.credentials)  # access or refresh, either revocable
    await blacklist_token(payload)                   # FIX: actually hits Redis SETEX
    if body and body.refresh_token:
        try:
            await blacklist_token(decode_token(body.refresh_token, expected_type="refresh"))
        except HTTPException:
            pass  # already expired/invalid — nothing to revoke
    log.info("auth.logout", sub=payload.get("sub"))


@router.post("/refresh", response_model=TokenPair)
async def refresh(body: RefreshRequest) -> TokenPair:
    payload = decode_token(body.refresh_token, expected_type="refresh")
    if await is_blacklisted(payload["jti"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Refresh token revoked")

    sub = payload["sub"]
    roles = payload.get("roles", [])  # FIX: preserve original roles, never downgrade
    if not roles:
        # Defensive: fall back to the user store rather than silently granting viewer
        user = _USERS.get(sub)
        if not user:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown subject")
        roles = user["roles"]

    # Rotate: revoke the used refresh token so it is single-use
    await blacklist_token(payload)
    log.info("auth.refresh", sub=sub, roles=roles)
    return TokenPair(
        access_token=create_access_token(sub, roles),
        refresh_token=create_refresh_token(sub, roles),
    )
