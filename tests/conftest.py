"""Shared test fixtures and environment setup."""
import os

# Ensure tests never depend on a local .env or live services.
# JWT_SECRET must be >= 32 bytes or PyJWT emits InsecureKeyLengthWarning
# (RFC 7518 §3.2). Force it (not setdefault) so a short secret in a local
# .env can't leak into the test run and trip the warning.
os.environ["JWT_SECRET"] = "test-secret-key-at-least-32-bytes-long-for-hs256-xxxxx"
os.environ.setdefault("POSTGRES_HOST", "127.0.0.1")
os.environ.setdefault("EMBEDDING_DEVICE", "cpu")