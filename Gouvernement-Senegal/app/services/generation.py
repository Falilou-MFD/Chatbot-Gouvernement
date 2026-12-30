"""Construction du prompt, appels au LLM Gemini et mise en forme des sources."""

from __future__ import annotations

import logging
import re
from typing import AsyncIterator

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import Settings
from app.schemas.chat import Source
from app.services.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Tu es un assistant documentaire officiel au service des citoyens sénégalais.
Tu réponds aux questions à partir des extraits de documents fournis dans le message de l'utilisateur.

Règles strictes :
1. Réponds uniquement à partir des extraits fournis. N'utilise aucune connaissance extérieure.
2. Chaque affirmation importante doit être suivie d'une citation au format [n], où n est le numéro de la source (par exemple [1] ou [2]).
3. Si les extraits ne contiennent pas la réponse, dis-le clairement et n'invente rien. N'invente jamais de chiffre, de nom ni de date.
4. Si la question porte sur des informations absentes des extraits, réponds exactement : « Je ne trouve pas cette information dans les documents disponibles. »
5. Réponds dans la langue de l'utilisateur, de façon claire, structurée et concise.
6. Rappelle si nécessaire que l'IA peut faire des erreurs."""

REFUSAL_MESSAGE = (
    "Je ne trouve pas cette information dans les documents disponibles. "
    "Essayez de reformuler votre question ou consultez directement les documents officiels. "
    "L'IA peut faire des erreurs."
)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_SNIPPET_MAX_LENGTH = 280
_REFUSAL_MARKER = "je ne trouve pas cette information"


def is_refusal(answer: str) -> bool:
    """Détecte si la réponse du LLM est un refus (« information absente des documents »)."""
    return _REFUSAL_MARKER in answer.casefold()


def build_context(retrieved: list[RetrievedChunk]) -> str:
    """Formate les extraits numérotés [Source n] pour le prompt."""
    blocks = []
    for index, item in enumerate(retrieved, start=1):
        chunk = item.chunk
        blocks.append(
            f"[Source {index}] {chunk.title} — page {chunk.page} (fichier : {chunk.source})\n{chunk.content}"
        )
    return "\n\n".join(blocks)


def build_messages(
    query: str,
    retrieved: list[RetrievedChunk],
    history: list[tuple[str, str]] | None = None,
    max_history_turns: int = 6,
) -> list[BaseMessage]:
    """Construit la liste de messages envoyée au LLM (system + historique + question contextualisée)."""
    messages: list[BaseMessage] = [SystemMessage(content=SYSTEM_PROMPT)]
    if history:
        recent = history[-(max_history_turns * 2) :]
        for role, content in recent:
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
    user_content = (
        "Extraits des documents :\n\n"
        f"{build_context(retrieved)}\n\n"
        "---\n"
        f"Question : {query}"
    )
    messages.append(HumanMessage(content=user_content))
    return messages


def build_sources(retrieved: list[RetrievedChunk]) -> list[Source]:
    """Convertit les chunks récupérés en sources structurées pour le client (sans chemin serveur)."""
    sources: list[Source] = []
    for index, item in enumerate(retrieved, start=1):
        chunk = item.chunk
        snippet = re.sub(r"\s+", " ", chunk.content).strip()
        if len(snippet) > _SNIPPET_MAX_LENGTH:
            snippet = snippet[: _SNIPPET_MAX_LENGTH - 1].rstrip() + "…"
        score = item.dense_score if item.dense_score is not None else item.rrf_score
        sources.append(
            Source(
                index=index,
                title=chunk.title,
                document=chunk.source,
                page=chunk.page,
                snippet=snippet,
                score=round(float(score), 4),
            )
        )
    return sources


def extract_cited_indices(answer: str) -> list[int]:
    """Retourne les numéros de sources effectivement cités dans la réponse."""
    return sorted({int(match) for match in _CITATION_RE.findall(answer)})


def _content_to_text(content: object) -> str:
    """Normalise le contenu d'un message LangChain (str ou liste de blocs)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


class LLMGenerator:
    """Enveloppe autour de ChatGoogleGenerativeAI (réponse complète ou en streaming)."""

    def __init__(self, settings: Settings) -> None:
        self._model = ChatGoogleGenerativeAI(
            model=settings.llm_model,
            google_api_key=settings.google_api_key,
            temperature=settings.temperature,
        )

    async def agenerate(self, messages: list[BaseMessage]) -> str:
        response = await self._model.ainvoke(messages)
        return _content_to_text(response.content).strip()

    async def astream(self, messages: list[BaseMessage]) -> AsyncIterator[str]:
        async for chunk in self._model.astream(messages):
            text = _content_to_text(chunk.content)
            if text:
                yield text
