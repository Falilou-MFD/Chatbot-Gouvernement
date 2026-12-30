"""Routes de conversation : réponse complète et streaming SSE."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_rag, get_settings
from app.core.config import Settings
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag import GenerationError, ServiceNotReadyError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["chat"])

NOT_READY_DETAIL = (
    "Le service documentaire n'est pas prêt (index indisponible ou en cours d'initialisation). "
    "Réessayez dans quelques instants."
)
GENERATION_DETAIL = "Le service de génération est momentanément indisponible. Réessayez plus tard."


def _check_query_length(query: str, settings: Settings) -> None:
    if len(query) > settings.max_query_length:
        raise HTTPException(
            status_code=422,
            detail=f"La question dépasse la longueur maximale de {settings.max_query_length} caractères.",
        )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("", response_model=ChatResponse, summary="Poser une question")
async def ask_question(
    payload: ChatRequest,
    rag=Depends(get_rag),
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    _check_query_length(payload.query, settings)
    try:
        return await rag.answer(payload.query, payload.conversation_id)
    except ServiceNotReadyError:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_READY_DETAIL)
    except GenerationError:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=GENERATION_DETAIL)


@router.post("/stream", summary="Poser une question (réponse en streaming SSE)")
async def stream_question(
    payload: ChatRequest,
    rag=Depends(get_rag),
    settings: Settings = Depends(get_settings),
) -> StreamingResponse:
    _check_query_length(payload.query, settings)
    if not getattr(rag, "ready", False):
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=NOT_READY_DETAIL)

    async def event_generator():
        try:
            async for event in rag.stream(payload.query, payload.conversation_id):
                yield _sse(event["event"], event["data"])
        except ServiceNotReadyError:
            yield _sse("error", {"detail": NOT_READY_DETAIL})
        except GenerationError:
            yield _sse("error", {"detail": GENERATION_DETAIL})
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Erreur inattendue pendant le streaming")
            yield _sse("error", {"detail": "Une erreur interne est survenue."})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
