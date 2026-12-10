import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
import jwt
from jwt import ExpiredSignatureError, InvalidTokenError

from app.core.config import settings
from app.core.exceptions import AuthenticationError

# Precomputed bcrypt hash used when a user email is not found so sign-in timing
# stays consistent and prevents user-enumeration via timing side channels.
_DUMMY_PASSWORD_HASH = bcrypt.hashpw(b"dummy-timing-guard", bcrypt.gensalt()).decode("utf-8")


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt."""
    password_bytes = password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password cannot exceed 72 bytes.")
    return bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        return False
    try:
        return bcrypt.checkpw(password_bytes, hashed_password.encode("utf-8"))
    except ValueError:
        return False


async def hash_password_async(password: str) -> str:
    """Run CPU-bound bcrypt hashing off the asyncio event loop."""
    return await asyncio.to_thread(hash_password, password)


async def verify_password_async(plain_password: str, hashed_password: str) -> bool:
    """Run CPU-bound bcrypt verification off the asyncio event loop."""
    return await asyncio.to_thread(verify_password, plain_password, hashed_password)


async def run_dummy_password_check() -> None:
    """Consume constant bcrypt time when an account lookup misses."""
    await verify_password_async("dummy-timing-guard", _DUMMY_PASSWORD_HASH)


def _build_token(
    subject: str | int,
    *,
    token_type: str,
    expires_delta: timedelta,
    extra_claims: dict[str, Any] | None = None,
) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": str(subject),
        "type": token_type,
        "iat": now,
        "exp": now + expires_delta,
        "jti": uuid.uuid4().hex,
    }
    if extra_claims:
        payload.update(extra_claims)
    return jwt.encode(payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM)


def create_access_token(
    subject: str | int,
    *,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Create a signed JWT access token and return `(token, expires_in_seconds)`."""
    expires_delta = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    token = _build_token(
        subject,
        token_type="access",
        expires_delta=expires_delta,
        extra_claims=extra_claims,
    )
    return token, int(expires_delta.total_seconds())


def create_refresh_token(subject: str | int) -> str:
    """Create a signed JWT refresh token."""
    expires_delta = timedelta(days=settings.REFRESH_TOKEN_EXPIRE_DAYS)
    return _build_token(
        subject,
        token_type="refresh",
        expires_delta=expires_delta,
    )


def decode_token(token: str, *, expected_type: str = "access") -> dict[str, Any]:
    """Decode and validate a JWT token, enforcing token type and required claims."""
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[settings.JWT_ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
    except ExpiredSignatureError as exc:
        raise AuthenticationError(
            "Token has expired.",
            code="TOKEN_EXPIRED",
        ) from exc
    except InvalidTokenError as exc:
        raise AuthenticationError(
            "Invalid authentication token.",
            code="INVALID_TOKEN",
        ) from exc

    if payload.get("type") != expected_type or not payload.get("sub"):
        raise AuthenticationError(
            "Invalid authentication token.",
            code="INVALID_TOKEN",
        )

    return payload


ACCESS_COOKIE = "setu_access"
