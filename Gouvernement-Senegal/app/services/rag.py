"""Service RAG : orchestration retrieval → génération → sources → historique."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.core.config import Settings
from app.schemas.chat import ChatResponse, DocumentSummary
from app.services.conversations import ConversationStore
from app.services.generation import (
    REFUSAL_MESSAGE,
    LLMGenerator,
    build_messages,
    build_sources,
    is_refusal,
)
from app.services.ingestion import load_chunks_from_documents
from app.services.retrieval import PersistentVectorStore, build_search_query

logger = logging.getLogger(__name__)


class ServiceNotReadyError(RuntimeError):
    """L'index documentaire n'est pas disponible."""


class GenerationError(RuntimeError):
    """Le LLM n'a pas pu produire de réponse."""


class RAGService:
    def __init__(
        self,
        settings: Settings,
        store: PersistentVectorStore | None = None,
        generator: LLMGenerator | None = None,
        conversations: ConversationStore | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.generator = generator
        self.conversations = conversations or ConversationStore(
            max_conversations=settings.max_conversations,
            ttl_seconds=settings.conversation_ttl_seconds,
            max_turns=settings.max_history_turns,
        )
        self.ready = False
        self.error: str | None = None

    # --- Initialisation ---------------------------------------------------
    def _create_store(self) -> PersistentVectorStore:
        settings = self.settings
        common = {
            "model": settings.embedding_model,
            "api_key": settings.google_api_key,
        }
        if settings.embedding_output_dimensionality:
            common["output_dimensionality"] = settings.embedding_output_dimensionality
        document_embeddings = GoogleGenerativeAIEmbeddings(
            task_type=settings.embedding_task_type_document, **common
        )
        query_embeddings = GoogleGenerativeAIEmbeddings(
            task_type=settings.embedding_task_type_query, **common
        )
        return PersistentVectorStore(settings, document_embeddings, query_embeddings)

    async def initialize(self) -> None:
        """Charge l'index persisté, ou le reconstruit si nécessaire (auto_build_index)."""
        settings = self.settings
        self.ready = False
        self.error = None
        try:
            if not settings.google_api_key:
                raise RuntimeError("GOOGLE_API_KEY manquante dans l'environnement ou le fichier .env.")
            if self.store is None:
                self.store = self._create_store()
            if self.generator is None:
                self.generator = LLMGenerator(settings)

            if await asyncio.to_thread(self.store.load):
                logger.info(
                    "Index chargé : %d chunks, %d documents (%s).",
                    len(self.store.chunks),
                    len({chunk.source for chunk in self.store.chunks}),
                    self.store.created_at or "date inconnue",
                )
            else:
                if not settings.auto_build_index:
                    raise RuntimeError(
                        "Index documentaire introuvable ou obsolète. Lancez « python scripts/ingest.py »."
                    )
                logger.info("Construction de l'index documentaire à partir de %s...", settings.docs_path)
                chunks = await asyncio.to_thread(
                    load_chunks_from_documents,
                    settings.docs_path,
                    settings.chunk_size_words,
                    settings.chunk_overlap_words,
                )
                last_logged = 0

                def _progress(done: int, total: int) -> None:
                    nonlocal last_logged
                    if done == total or done - last_logged >= 32:
                        last_logged = done
                        logger.info("Encodage des chunks : %d/%d", done, total)

                await asyncio.to_thread(self.store.build, chunks, _progress)
                await asyncio.to_thread(self.store.save)
                logger.info("Index construit et sauvegardé : %d chunks.", len(chunks))
            self.ready = True
        except Exception as exc:  # le service reste up mais non prêt (/ready renvoie 503)
            self.ready = False
            self.error = str(exc)
            logger.exception("Initialisation du service RAG impossible : %s", exc)

    # --- Introspection ----------------------------------------------------
    def stats(self) -> dict:
        if self.store is None or not self.store.is_loaded():
            return {"documents": 0, "chunks": 0, "error": self.error}
        return {
            "documents": len({chunk.source for chunk in self.store.chunks}),
            "chunks": len(self.store.chunks),
            "error": self.error,
        }

    def documents(self) -> list[DocumentSummary]:
        if self.store is None or not self.store.is_loaded():
            return []
        grouped: dict[str, dict] = {}
        for chunk in self.store.chunks:
            entry = grouped.get(chunk.source)
            if entry is None:
                entry = {
                    "document": chunk.source,
                    "title": chunk.title,
                    "doc_type": chunk.doc_type,
                    "date": chunk.date,
                    "pages": chunk.page,
                    "chunks": 0,
                }
                grouped[chunk.source] = entry
            entry["pages"] = max(entry["pages"], chunk.page)
            entry["chunks"] += 1
        return [DocumentSummary(**entry) for entry in grouped.values()]

    # --- Helpers ----------------------------------------------------------
    def _ensure_ready(self) -> None:
        if not self.ready or self.store is None or not self.store.is_loaded():
            raise ServiceNotReadyError(self.error or "Index documentaire non initialisé.")

    async def _retrieve(self, query: str, history: list[tuple[str, str]]):
        search_query = build_search_query(query, history)
        assert self.store is not None
        return await asyncio.to_thread(self.store.search, search_query)

    # --- Cas d'usage ------------------------------------------------------
    async def answer(self, query: str, conversation_id: str | None = None) -> ChatResponse:
        started = time.perf_counter()
        self._ensure_ready()
        assert self.store is not None and self.generator is not None

        conv_id = conversation_id or self.conversations.new_id()
        history = self.conversations.get_history(conv_id)

        retrieved = await self._retrieve(query, history)
        if not retrieved:
            answer, sources = REFUSAL_MESSAGE, []
        else:
            messages = build_messages(
                query, retrieved, history, max_history_turns=self.settings.max_history_turns
            )
            try:
                answer = await self.generator.agenerate(messages)
            except Exception as exc:
                logger.exception("Échec de la génération pour la conversation %s", conv_id)
                raise GenerationError("Erreur lors de la génération de la réponse.") from exc
            if not answer:
                answer = REFUSAL_MESSAGE
            # Défense en profondeur : si le LLM refuse de répondre, on ne renvoie pas de sources
            # (le retrieval a pu laisser passer une question limite malgré le seuil).
            sources = [] if is_refusal(answer) else build_sources(retrieved)

        self.conversations.append(conv_id, query, answer)
        return ChatResponse(
            answer=answer,
            sources=sources,
            conversation_id=conv_id,
            model=self.settings.llm_model,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def stream(
        self, query: str, conversation_id: str | None = None
    ) -> AsyncIterator[dict]:
        """Génère des événements SSE : sources → token* → done (ou error côté route)."""
        started = time.perf_counter()
        self._ensure_ready()
        assert self.store is not None and self.generator is not None

        conv_id = conversation_id or self.conversations.new_id()
        history = self.conversations.get_history(conv_id)
        retrieved = await self._retrieve(query, history)
        sources = build_sources(retrieved) if retrieved else []

        yield {
            "event": "sources",
            "data": {
                "sources": [source.model_dump() for source in sources],
                "conversation_id": conv_id,
            },
        }

        if not retrieved:
            answer = REFUSAL_MESSAGE
            yield {"event": "token", "data": {"text": answer}}
            self.conversations.append(conv_id, query, answer)
            yield {
                "event": "done",
                "data": {
                    "answer": answer,
                    "sources": [],
                    "conversation_id": conv_id,
                    "model": self.settings.llm_model,
                    "latency_ms": int((time.perf_counter() - started) * 1000),
                },
            }
            return

        messages = build_messages(
            query, retrieved, history, max_history_turns=self.settings.max_history_turns
        )
        parts: list[str] = []
        try:
            async for text in self.generator.astream(messages):
                parts.append(text)
                yield {"event": "token", "data": {"text": text}}
        except Exception as exc:
            logger.exception("Échec du streaming pour la conversation %s", conv_id)
            raise GenerationError("Erreur lors de la génération de la réponse.") from exc

        answer = "".join(parts).strip() or REFUSAL_MESSAGE
        if is_refusal(answer):
            sources = []
        self.conversations.append(conv_id, query, answer)
        yield {
            "event": "done",
            "data": {
                "answer": answer,
                "sources": [source.model_dump() for source in sources],
                "conversation_id": conv_id,
                "model": self.settings.llm_model,
                "latency_ms": int((time.perf_counter() - started) * 1000),
            },
        }
