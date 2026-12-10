from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.models import User
from app.auth.schemas import AuthResponse, SignUpRequest, TokenResponse, UserResponse
from app.core.exceptions import AuthenticationError, ConflictError, ForbiddenError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password_async,
    run_dummy_password_check,
    verify_password_async,
)


def normalize_email(email: str) -> str:
    """Normalize an email address for consistent lookup and storage."""
    return email.strip().lower()


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    """Fetch a user record by normalized email."""
    normalized = normalize_email(email)
    result = await db.execute(select(User).where(User.email == normalized))
    return result.scalar_one_or_none()


async def get_user_by_id(db: AsyncSession, user_id: int) -> User | None:
    """Fetch a user record by primary key ID."""
    result = await db.execute(select(User).where(User.id == user_id))
    return result.scalar_one_or_none()


async def create_user(db: AsyncSession, payload: SignUpRequest) -> User:
    """Create a new user account after validating uniqueness and hashing the password."""
    email = normalize_email(str(payload.email))
    existing_user = await get_user_by_email(db, email)
    if existing_user is not None:
        raise ConflictError(
            "An account with this email already exists.",
            code="EMAIL_ALREADY_REGISTERED",
        )

    hashed_password = await hash_password_async(payload.password)
    user = User(
        email=email,
        name=payload.name,
        hashed_password=hashed_password,
    )
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ConflictError(
            "An account with this email already exists.",
            code="EMAIL_ALREADY_REGISTERED",
        ) from exc

    await db.refresh(user)
    return user


async def authenticate_user(db: AsyncSession, email: str, password: str) -> User:
    """Verify email/password credentials and ensure the account is active."""
    user = await get_user_by_email(db, email)
    if user is None:
        await run_dummy_password_check()
        raise AuthenticationError(
            "Invalid email or password.",
            code="INVALID_CREDENTIALS",
        )

    is_valid = await verify_password_async(password, user.hashed_password)
    if not is_valid:
        raise AuthenticationError(
            "Invalid email or password.",
            code="INVALID_CREDENTIALS",
        )

    if not user.is_active:
        raise ForbiddenError(
            "This account is inactive.",
            code="ACCOUNT_INACTIVE",
        )

    return user


def issue_tokens_for_user(user: User) -> TokenResponse:
    """Issue an access token and refresh token pair for the given user."""
    access_token, expires_in = create_access_token(
        user.id,
        extra_claims={"email": user.email},
    )
    refresh_token = create_refresh_token(user.id)
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=expires_in,
    )


def build_auth_response(user: User) -> AuthResponse:
    """Construct the standard sign-up / sign-in response payload."""
    return AuthResponse(
        user=UserResponse.model_validate(user),
        tokens=issue_tokens_for_user(user),
    )


async def refresh_user_tokens(db: AsyncSession, refresh_token: str) -> TokenResponse:
    """Validate a refresh token and return a newly minted token pair."""
    payload = decode_token(refresh_token, expected_type="refresh")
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
            "Invalid authentication token.",
            code="INVALID_TOKEN",
        )
    if not user.is_active:
        raise ForbiddenError(
            "This account is inactive.",
            code="ACCOUNT_INACTIVE",
        )

    return issue_tokens_for_user(user)
