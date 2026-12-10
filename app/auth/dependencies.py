from fastapi import Depends
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.models import User
from app.auth.service import get_user_by_id
from app.core.config import settings
from app.core.exceptions import AuthenticationError, ForbiddenError
from app.core.security import decode_token
from app.db.session import get_db

oauth2_scheme = OAuth2PasswordBearer(
    tokenUrl=f"{settings.API_V1_PREFIX}/auth/token",
    auto_error=False,
)


async def get_current_user(
    token: str | None = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """Resolve and validate the currently authenticated user from a Bearer JWT."""
    if not token:
        raise AuthenticationError(
            "Authentication credentials were not provided.",
            code="NOT_AUTHENTICATED",
        )

    payload = decode_token(token, expected_type="access")
    try:
        user_id = int(payload["sub"])
    except (TypeError, ValueError) as exc:
        raise AuthenticationError(
            "Invalid authentication token.",
            code="INVALID_TOKEN",
        ) from exc

    user = await get_user_by_id(db, user_id)
    if user is None:
        raise AuthenticationError(
            "Could not validate credentials.",
            code="INVALID_TOKEN",
        )

    return user


async def get_current_active_user(
    current_user: User = Depends(get_current_user),
) -> User:
    """Ensure the authenticated user account is active."""
    if not current_user.is_active:
        raise ForbiddenError(
            "This account is inactive.",
            code="ACCOUNT_INACTIVE",
        )
    return current_user
