"""Application FastAPI : création, middlewares, cycle de vie et routes."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import chat, documents, health
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging
from app.services.rag import RAGService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, rag_service=None) -> FastAPI:
    """Fabrique l'application. ``rag_service`` permet d'injecter un service (tests, mocks)."""
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    rag = rag_service if rag_service is not None else RAGService(settings)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info(
            "Démarrage de l'API (LLM=%s, embeddings=%s)",
            settings.llm_model,
            settings.embedding_model,
        )
        try:
            await rag.initialize()
        except Exception:
            logger.exception("Erreur pendant l'initialisation du service RAG")
        yield
        logger.info("Arrêt de l'API")

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "API RAG pour interroger les documents officiels du Gouvernement sénégalais "
            "(conseils des ministres, budget). Réponses sourcées avec citations."
        ),
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.rag = rag

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "[%s] Erreur non gérée sur %s %s", request_id, request.method, request.url.path
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Une erreur interne est survenue.", "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "[%s] %s %s -> %s (%.0f ms)",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    application.include_router(health.router)
    application.include_router(chat.router, prefix="/api/v1")
    application.include_router(documents.router, prefix="/api/v1")
    return application


app = create_app()
