import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from socketio import ASGIApp
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.db.session import close_db, init_db
from app.voice import load_model, sio


def configure_logging() -> None:
    """Configure application logging verbosity based on DEBUG setting."""
    logging.basicConfig(
        level=logging.DEBUG if settings.DEBUG else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle."""
    if settings.AUTO_CREATE_TABLES:
        await init_db()
    try:
        await load_model()
        if settings.PRELOAD_RETRIEVER:
            from app.rag.services.retrieval import Retriever

            async with Retriever.open() as retriever:
                _app.state.retriever = retriever
                yield
        else:
            yield
    finally:
        await close_db()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    configure_logging()
    application = FastAPI(
        title=settings.APP_NAME,
        debug=settings.DEBUG,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(application)
    application.include_router(api_router, prefix=settings.API_V1_PREFIX)

    @application.get("/", tags=["Health"])
    async def root() -> dict[str, str]:
        return {
            "service": settings.APP_NAME,
            "environment": settings.ENVIRONMENT,
            "status": "ok",
        }

    @application.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        return {"status": "healthy"}

    return application


app = ASGIApp(sio, other_asgi_app=create_app())
