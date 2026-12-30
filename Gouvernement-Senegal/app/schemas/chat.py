"""Schémas Pydantic de l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, description="Question de l'utilisateur")
    conversation_id: str | None = Field(
        default=None, max_length=64, description="Identifiant de conversation (multi-tour)"
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("La question ne doit pas être vide.")
        return value

    @field_validator("conversation_id")
    @classmethod
    def clean_conversation_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class Source(BaseModel):
    index: int = Field(..., description="Numéro de la source utilisé dans les citations [n]")
    title: str
    document: str = Field(..., description="Nom du fichier source (sans chemin serveur)")
    page: int
    snippet: str
    score: float = Field(..., description="Score de pertinence (similarité cosinus)")


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    conversation_id: str
    model: str
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    version: str
    model: str


class ReadyResponse(BaseModel):
    ready: bool
    documents: int = 0
    chunks: int = 0
    embedding_model: str
    llm_model: str
    error: str | None = None


class DocumentSummary(BaseModel):
    document: str
    title: str
    doc_type: str
    date: str | None = None
    pages: int
    chunks: int
