"""Routes système : racine, liveness, readiness."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from app.api.deps import get_rag, get_settings
from app.core.config import Settings
from app.schemas.chat import HealthResponse, ReadyResponse

router = APIRouter(tags=["system"])


@router.get("/", include_in_schema=False)
def read_root(settings: Settings = Depends(get_settings)) -> dict:
    return {
        "status": "L'API est en ligne",
        "model": settings.llm_model,
        "api": "/api/v1",
        "docs": "/docs",
    }


@router.get("/health", response_model=HealthResponse, summary="Liveness")
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", version=settings.app_version, model=settings.llm_model)


@router.get("/ready", response_model=ReadyResponse, summary="Readiness (index documentaire chargé)")
def ready(
    response: Response,
    rag=Depends(get_rag),
    settings: Settings = Depends(get_settings),
) -> ReadyResponse:
    stats = rag.stats() if hasattr(rag, "stats") else {}
    is_ready = bool(getattr(rag, "ready", False))
    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadyResponse(
        ready=is_ready,
        documents=stats.get("documents", 0),
        chunks=stats.get("chunks", 0),
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        error=stats.get("error"),
    )
