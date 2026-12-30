"""Route de listing des documents indexés."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_rag
from app.schemas.chat import DocumentSummary

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=list[DocumentSummary], summary="Documents indexés")
def list_documents(rag=Depends(get_rag)) -> list[DocumentSummary]:
    return rag.documents()
