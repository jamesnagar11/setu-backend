from typing import Annotated

from fastapi import APIRouter, Cookie, Depends, Response, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import service
from app.auth.dependencies import get_current_active_user, get_current_user
from app.auth.models import User
from app.auth.schemas import (
    AuthResponse,
    RefreshTokenRequest,
    SignInRequest,
    SignUpRequest,
    TokenResponse,
    UserResponse,
)
from app.db.session import get_db
from app.core.config import settings
from app.core.security import ACCESS_COOKIE as COOKIE

def set_access_cookie(response: Response, auth: AuthResponse) -> AuthResponse:
    response.set_cookie(
        COOKIE, auth.tokens.access_token, max_age=auth.tokens.expires_in,
        httponly=True, secure=settings.ENVIRONMENT in ("production", "staging"),
        samesite="strict",
    )
    return auth


router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post(
    "/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def sign_up(
    payload: SignUpRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    """Create a new user and return their profile along with JWT tokens."""
    user = await service.create_user(db, payload)
    return set_access_cookie(response, service.build_auth_response(user))


@router.post(
    "/signin",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user with email and password",
)
async def sign_in(
    payload: SignInRequest,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> AuthResponse:
    """Authenticate an existing user and return their profile along with JWT tokens."""
    user = await service.authenticate_user(db, str(payload.email), payload.password)
    return set_access_cookie(response, service.build_auth_response(user))


@router.post(
    "/token",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="OAuth2 password token endpoint",
)
async def login_for_access_token(
    form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Issue JWT tokens from standard OAuth2 form credentials (`username` = email)."""
    user = await service.authenticate_user(db, form_data.username, form_data.password)
    return service.issue_tokens_for_user(user)


@router.post(
    "/refresh",
    response_model=TokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Refresh access and refresh tokens",
)
async def refresh_token(
    payload: RefreshTokenRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Validate a refresh token and issue a fresh token pair."""
    return await service.refresh_user_tokens(db, payload.refresh_token)


@router.get(
    "/me",
    response_model=UserResponse,
    status_code=status.HTTP_200_OK,
    summary="Get current authenticated user",
)
async def get_me(
    current_user: User = Depends(get_current_active_user),
) -> User:
    """Return the profile of the currently authenticated user."""
    return current_user


@router.get("/session")
async def browser_session(
    response: Response,
    token: Annotated[str | None, Cookie(alias=COOKIE)] = None,
    db: AsyncSession = Depends(get_db),
) -> dict[str, UserResponse]:
    response.headers["Cache-Control"] = "no-store"
    user = await get_current_user(token, db)
    return {"user": UserResponse.model_validate(await get_current_active_user(user))}


@router.post("/sign-out", status_code=204)
async def browser_sign_out(response: Response) -> None:
    response.delete_cookie(COOKIE)
