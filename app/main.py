import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from socketio import ASGIApp

from app.agent.providers import create_provider
from app.api.v1.router import api_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.db.session import close_db, init_db
from app.memory.service import MemoryService
from app.memory.summaries.llm import LLMSummarizer
from app.voice import load_model, sio
from app.workflow.intent import open_classifier
from app.workflow.runtime import LazySearch, Workflow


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
    provider = None
    worker = None
    try:
        provider = _app.state.llm = create_provider()
        summarizer = LLMSummarizer(
            provider,
            f"{settings.LLM_PROVIDER}/{settings.LLM_MODEL}",
            settings.MEMORY_WINDOW - settings.MEMORY_OUTPUT_RESERVE,
        )
        memory = _app.state.memory = MemoryService(
            counter=provider.counter, summarizer=summarizer
        )
        try:
            await load_model()
        except Exception:
            logging.getLogger(__name__).exception(
                "Speech unavailable. Text remains enabled."
            )
        if settings.MEMORY_SUMMARY_WORKER:
            worker = asyncio.create_task(memory.summaries.worker())
        async with AsyncExitStack() as stack:
            search = LazySearch(stack)
            _app.state.workflow = Workflow(
                memory, provider, search, classifier=await open_classifier(stack)
            )
            if settings.PRELOAD_RETRIEVER:
                _app.state.retriever = await search.open()
            from app import realtime

            realtime.workflow = _app.state.workflow
            yield
            realtime.workflow = None
    finally:
        if worker:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if provider:
            await provider.aclose()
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
