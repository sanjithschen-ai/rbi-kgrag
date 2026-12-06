"""JWT creation/validation + Redis blacklist.

Fixes encoded here:
- logout now actually blacklists (Redis SETEX keyed by jti, TTL = remaining
  token lifetime), so a logged-out token is rejected everywhere.
- refresh preserves the original ``roles`` claim verbatim — no silent
  downgrade to ``viewer``.
"""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
import redis.asyncio as aioredis
import structlog
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_settings

log = structlog.get_logger(__name__)

bearer_scheme = HTTPBearer(auto_error=False)

_redis: aioredis.Redis | None = None

BLACKLIST_PREFIX = "kgrag:token:blacklist:"


def get_redis() -> aioredis.Redis:
    global _redis
    if _redis is None:
        _redis = aioredis.from_url(get_settings().redis_url, decode_responses=True)
    return _redis


def hash_password(password: str) -> str:
    # bcrypt operates on the first 72 bytes only; truncate explicitly so
    # behaviour is deterministic instead of raising on long passwords.
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(plain.encode("utf-8")[:72], hashed.encode("utf-8"))
    except ValueError:
        return False


def _create_token(sub: str, roles: list[str], token_type: str, minutes: int) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {
        "sub": sub,
        "roles": roles,           # roles travel in every token — refresh copies them
        "type": token_type,
        "jti": str(uuid.uuid4()),
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=minutes)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def create_access_token(sub: str, roles: list[str]) -> str:
    return _create_token(sub, roles, "access", get_settings().access_token_minutes)


def create_refresh_token(sub: str, roles: list[str]) -> str:
    return _create_token(sub, roles, "refresh", get_settings().refresh_token_minutes)


def decode_token(token: str, expected_type: str | None = None) -> dict:
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token expired") from None
    except jwt.InvalidTokenError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token") from None
    if expected_type and payload.get("type") != expected_type:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, f"Expected {expected_type} token")
    return payload


async def is_blacklisted(jti: str) -> bool:
    """Best-effort revocation check.

    If Redis is briefly unavailable we log and treat the token as not
    revoked rather than turning every authenticated request into a 500.
    JWT signature and expiry are still fully enforced by decode_token;
    the blacklist is an additional revocation layer on top.
    """
    try:
        return bool(await get_redis().exists(BLACKLIST_PREFIX + jti))
    except Exception as exc:  # noqa: BLE001
        log.warning("auth.blacklist_check_unavailable", error=str(exc))
        return False


async def blacklist_token(payload: dict) -> None:
    """SETEX with TTL = remaining lifetime of the token (fix: logout works).

    Best-effort: if Redis is unavailable the revocation is skipped with a
    loud warning instead of failing logout/refresh entirely — the token
    then simply remains valid until its natural expiry.
    """
    jti = payload.get("jti")
    exp = payload.get("exp", 0)
    ttl = max(int(exp - time.time()), 1)
    try:
        await get_redis().setex(BLACKLIST_PREFIX + jti, ttl, "1")
        log.info("auth.token_blacklisted", jti=jti, ttl=ttl)
    except Exception as exc:  # noqa: BLE001
        log.warning("auth.blacklist_write_failed", jti=jti, error=str(exc))


async def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict:
    """Dependency: validates bearer token, rejects blacklisted jtis."""
    if credentials is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing bearer token")
    payload = decode_token(credentials.credentials, expected_type="access")
    if await is_blacklisted(payload["jti"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token revoked")
    return payload


def require_roles(*allowed: str):
    async def _checker(user: dict = Depends(get_current_user)) -> dict:
        roles = set(user.get("roles", []))
        if not roles.intersection(allowed) and "admin" not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient role")
        return user

    return _checker
