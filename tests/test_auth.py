from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import jwt
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth import service
from app.auth.models import User
from app.core.config import settings
from app.db.base import Base
from app.db.session import _prepare_async_database_config, get_db
from app.main import create_app


@pytest_asyncio.fixture
async def db_session(tmp_path) -> AsyncIterator[AsyncSession]:
    db_file = tmp_path / "test_auth.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_maker() as session:
        yield session

    await engine.dispose()


@pytest_asyncio.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    app = create_app()

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        yield async_client


@pytest.mark.asyncio
async def test_health_endpoints(client: AsyncClient) -> None:
    root_res = await client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["status"] == "ok"

    health_res = await client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json() == {"status": "healthy"}


def test_postgres_url_normalization_for_neon() -> None:
    raw = "postgresql://user:pass@host.neon.tech/neondb?sslmode=require&channel_binding=require"
    normalized, connect_args = _prepare_async_database_config(raw)
    assert normalized == "postgresql+asyncpg://user:pass@host.neon.tech/neondb"
    assert "ssl" in connect_args


@pytest.mark.asyncio
async def test_signup_success_and_normalizes_email(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "  Alice@Example.COM ",
            "name": "  Alice Smith  ",
            "password": "StrongPassword1",
        },
    )
    assert response.status_code == 201
    data = response.json()

    assert data["user"]["email"] == "alice@example.com"
    assert data["user"]["name"] == "Alice Smith"
    assert data["user"]["is_active"] is True
    assert "password" not in data["user"]
    assert "hashed_password" not in data["user"]
    assert data["tokens"]["token_type"] == "bearer"
    assert data["tokens"]["expires_in"] > 0
    assert data["tokens"]["access_token"]
    assert data["tokens"]["refresh_token"]


@pytest.mark.asyncio
async def test_signup_duplicate_email_returns_409(client: AsyncClient) -> None:
    payload = {
        "email": "bob@example.com",
        "name": "Bob",
        "password": "StrongPassword1",
    }
    first = await client.post("/api/v1/auth/signup", json=payload)
    assert first.status_code == 201

    duplicate = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "BOB@example.com",
            "name": "Bob Two",
            "password": "AnotherPassword1",
        },
    )
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["code"] == "EMAIL_ALREADY_REGISTERED"


@pytest.mark.asyncio
async def test_signup_validation_errors(client: AsyncClient) -> None:
    weak_pw = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "charlie@example.com",
            "name": "Charlie",
            "password": "weak",
        },
    )
    assert weak_pw.status_code == 422
    assert weak_pw.json()["error"]["code"] == "VALIDATION_ERROR"

    no_digit_pw = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "charlie@example.com",
            "name": "Charlie",
            "password": "NoDigitsHere",
        },
    )
    assert no_digit_pw.status_code == 422
    assert no_digit_pw.json()["error"]["code"] == "VALIDATION_ERROR"

    blank_name = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "charlie@example.com",
            "name": "   ",
            "password": "StrongPassword1",
        },
    )
    assert blank_name.status_code == 422


@pytest.mark.asyncio
async def test_signin_and_me_flow(client: AsyncClient) -> None:
    await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "dana@example.com",
            "name": "Dana",
            "password": "StrongPassword1",
        },
    )

    signin_res = await client.post(
        "/api/v1/auth/signin",
        json={
            "email": "DANA@example.com",
            "password": "StrongPassword1",
        },
    )
    assert signin_res.status_code == 200
    signin_data = signin_res.json()
    access_token = signin_data["tokens"]["access_token"]
    refresh_token = signin_data["tokens"]["refresh_token"]

    me_res = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "dana@example.com"

    # Refresh token cannot be used as access token
    wrong_type_me = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {refresh_token}"},
    )
    assert wrong_type_me.status_code == 401
    assert wrong_type_me.json()["error"]["code"] == "INVALID_TOKEN"


@pytest.mark.asyncio
async def test_signin_invalid_credentials(client: AsyncClient) -> None:
    await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "eve@example.com",
            "name": "Eve",
            "password": "StrongPassword1",
        },
    )

    wrong_pw = await client.post(
        "/api/v1/auth/signin",
        json={"email": "eve@example.com", "password": "WrongPassword1"},
    )
    assert wrong_pw.status_code == 401
    assert wrong_pw.headers.get("www-authenticate") == "Bearer"
    assert wrong_pw.json()["error"]["code"] == "INVALID_CREDENTIALS"

    unknown_user = await client.post(
        "/api/v1/auth/signin",
        json={"email": "nobody@example.com", "password": "StrongPassword1"},
    )
    assert unknown_user.status_code == 401
    assert unknown_user.json()["error"]["code"] == "INVALID_CREDENTIALS"


@pytest.mark.asyncio
async def test_oauth2_token_and_refresh_endpoints(client: AsyncClient) -> None:
    await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "frank@example.com",
            "name": "Frank",
            "password": "StrongPassword1",
        },
    )

    token_res = await client.post(
        "/api/v1/auth/token",
        data={"username": "frank@example.com", "password": "StrongPassword1"},
    )
    assert token_res.status_code == 200
    tokens = token_res.json()
    assert tokens["token_type"] == "bearer"

    refresh_res = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["refresh_token"]},
    )
    assert refresh_res.status_code == 200
    assert refresh_res.json()["access_token"]

    # Access token cannot be used on refresh endpoint
    bad_refresh = await client.post(
        "/api/v1/auth/refresh",
        json={"refresh_token": tokens["access_token"]},
    )
    assert bad_refresh.status_code == 401
    assert bad_refresh.json()["error"]["code"] == "INVALID_TOKEN"


@pytest.mark.asyncio
async def test_expired_token_and_inactive_user(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    signup_res = await client.post(
        "/api/v1/auth/signup",
        json={
            "email": "grace@example.com",
            "name": "Grace",
            "password": "StrongPassword1",
        },
    )
    user_id = signup_res.json()["user"]["id"]
    access_token = signup_res.json()["tokens"]["access_token"]

    # Expired token returns TOKEN_EXPIRED
    expired_payload = {
        "sub": str(user_id),
        "type": "access",
        "iat": datetime.now(timezone.utc) - timedelta(hours=2),
        "exp": datetime.now(timezone.utc) - timedelta(hours=1),
    }
    expired_token = jwt.encode(
        expired_payload, settings.JWT_SECRET_KEY, algorithm=settings.JWT_ALGORITHM
    )
    expired_res = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert expired_res.status_code == 401
    assert expired_res.json()["error"]["code"] == "TOKEN_EXPIRED"

    # Missing auth header returns NOT_AUTHENTICATED
    unauth_res = await client.get("/api/v1/auth/me")
    assert unauth_res.status_code == 401
    assert unauth_res.json()["error"]["code"] == "NOT_AUTHENTICATED"

    # Deactivate user in DB
    user = await service.get_user_by_id(db_session, user_id)
    assert isinstance(user, User)
    user.is_active = False
    await db_session.commit()

    inactive_me = await client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert inactive_me.status_code == 403
    assert inactive_me.json()["error"]["code"] == "ACCOUNT_INACTIVE"

    inactive_signin = await client.post(
        "/api/v1/auth/signin",
        json={"email": "grace@example.com", "password": "StrongPassword1"},
    )
    assert inactive_signin.status_code == 403
    assert inactive_signin.json()["error"]["code"] == "ACCOUNT_INACTIVE"
