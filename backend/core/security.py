"""JWT issuing/verification, shared-password check and an in-memory rate limiter."""

from __future__ import annotations

import hmac
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone

import jwt

from app.config import Settings
from app.core.errors import AuthenticationError

ISSUER = "marginalia"
AUDIENCE = "marginalia-api"
SUBJECT = "workspace"  # one shared workspace; there are no per-user identities


def verify_password(settings: Settings, candidate: str) -> bool:
    """Constant-time comparison against the deployment secret APP_PASSWORD.

    The password is never stored in the database or logged; there is no password table to hash.
    """
    if settings.app_password is None:
        return False
    expected = settings.app_password.get_secret_value().encode()
    return hmac.compare_digest(candidate.encode(), expected)


def create_access_token(settings: Settings, *, now: datetime | None = None) -> tuple[str, int]:
    """Return (token, lifetime in seconds)."""
    issued = now or datetime.now(timezone.utc)
    lifetime = timedelta(minutes=settings.access_token_expire_minutes)
    claims = {
        "sub": SUBJECT,
        "iss": ISSUER,
        "aud": AUDIENCE,
        "iat": issued,
        "nbf": issued,
        "exp": issued + lifetime,
        "jti": uuid.uuid4().hex,
    }
    token = jwt.encode(claims, settings.jwt_secret_key.get_secret_value(), algorithm=settings.jwt_algorithm)
    return token, int(lifetime.total_seconds())


def decode_access_token(settings: Settings, token: str) -> dict:
    """Verify signature, expiry, issuer and audience. The algorithm is fixed by configuration, so a
    token claiming ``alg: none`` or a different algorithm is rejected."""
    try:
        return jwt.decode(
            token,
            settings.jwt_secret_key.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.ExpiredSignatureError:
        raise AuthenticationError("Token expired", user_message="Your session has expired. Sign in again.") from None
    except jwt.PyJWTError:
        raise AuthenticationError("Invalid token") from None


class SlidingWindowLimiter:
    """Allow at most ``limit`` hits per key in any ``window`` seconds. Per process, in memory:
    behind several workers each worker counts separately."""

    def __init__(self, limit: int, window: float = 60.0, *, clock=time.monotonic, max_keys: int = 10_000):
        self.limit = limit
        self.window = window
        self._clock = clock
        self._max_keys = max_keys
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> tuple[bool, int]:
        """Record a request. Returns (allowed, seconds until a slot frees up)."""
        if self.limit <= 0:
            return True, 0
        now = self._clock()
        with self._lock:
            if len(self._hits) > self._max_keys:
                self._prune(now)
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, max(1, int(self.window - (now - hits[0])) + 1)
            hits.append(now)
            return True, 0

    def _prune(self, now: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window]:
            del self._hits[key]
