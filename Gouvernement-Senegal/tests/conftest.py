"""Fixtures partagées des tests (PDF synthétiques, embeddings factices, générateur factice)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.core.config import Settings
from app.services.conversations import ConversationStore
from app.services.rag import RAGService
from app.services.retrieval import PersistentVectorStore

PAGE_HEADER = "COMMUNIQUE OFFICIEL DU CONSEIL DES MINISTRES"

CONSEIL_PAGES = [
    PAGE_HEADER
    + "\nLe Conseil des ministres du 7 janvier 2026 s'est tenu sous la présidence de Bassirou Diomaye FAYE. "
    "Le Chef de l'Etat a adressé ses vœux aux membres du Gouvernement.\n1",
    PAGE_HEADER
    + "\nAU TITRE DES COMMUNICATIONS DES MINISTRES\nLe ministre de la Justice a présenté un projet de réforme "
    "du système judiciaire. Le conseil a adopté plusieurs mesures individuelles et des textes législatifs.\n2",
    PAGE_HEADER
    + "\nAU TITRE DES MESURES INDIVIDUELLES\nLe conseil a nommé de nouveaux responsables dans l'administration "
    "publique et dans les services déconcentrés de l'Etat.\n3",
]

BUDGET_PAGES = [
    "NOTE AU PUBLIC - TOUT SAVOIR SUR LE BUDGET DE 2026\nLe budget 2026 du ministère de la Justice est arrêté à "
    "81 354 555 099 FCFA en autorisations d'engagement et 81 006 199 801 FCFA en crédits de paiement. "
    "Les recettes prévues sont de 6 188,8 milliards FCFA.\n1",
    "NOTE AU PUBLIC - TOUT SAVOIR SUR LE BUDGET DE 2026\nLe budget 2026 du ministère de l'Intérieur et de la "
    "Sécurité publique atteint 222 257 775 532 FCFA. La part destinée à l'intégration africaine représente "
    "18% des crédits.\n2",
]


def write_pdf(path: Path, pages: list[str]) -> None:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), text, fontsize=10, fontname="helv")
    document.save(str(path))
    document.close()


class KeywordEmbeddings(Embeddings):
    """Embeddings déterministes basés sur des mots-clés (pour tester sans appel API)."""

    KEYWORDS = ("budget", "justice", "conseil", "sécurité")

    def _vector(self, text: str, is_query: bool) -> list[float]:
        lowered = text.lower()
        flags = [1.0 if keyword in lowered else 0.0 for keyword in self.KEYWORDS]
        if not any(flags):
            return [0.0, 0.0, 0.0, 0.0, 1.0]
        return flags + [0.001]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text, is_query=False) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text, is_query=True)


class FakeGenerator:
    """Générateur factice qui enregistre les prompts reçus."""

    def __init__(
        self,
        answer: str = "Réponse de test [1].",
        stream_parts: tuple[str, ...] = ("Réponse ", "de test [1]."),
        fail: bool = False,
    ) -> None:
        self.answer = answer
        self.stream_parts = stream_parts
        self.fail = fail
        self.calls: list[list] = []

    async def agenerate(self, messages) -> str:
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("Erreur simulée du générateur")
        return self.answer

    async def astream(self, messages):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("Erreur simulée du générateur")
        for part in self.stream_parts:
            yield part


@pytest.fixture
def docs_folder(tmp_path: Path) -> Path:
    folder = tmp_path / "Donnees"
    folder.mkdir()
    write_pdf(folder / "conseil-des-ministres-7-janvier-2026.pdf", CONSEIL_PAGES)
    write_pdf(folder / "Budget_2026.pdf", BUDGET_PAGES)
    return folder


@pytest.fixture
def settings(tmp_path: Path, docs_folder: Path) -> Settings:
    return Settings(
        google_api_key="test-key",
        docs_folder=docs_folder,
        index_dir=tmp_path / "index",
        auto_build_index=True,
        chunk_size_words=30,
        chunk_overlap_words=8,
        top_k_dense=8,
        top_k_bm25=8,
        top_k_final=4,
        min_relevance_score=0.30,
        max_query_length=200,
        cors_origins="http://localhost:5173",
        llm_model="gemini-2.5-flash",
        embedding_model="gemini-embedding-001",
    )


@pytest.fixture
def vector_store(settings: Settings) -> PersistentVectorStore:
    store = PersistentVectorStore(settings, KeywordEmbeddings(), KeywordEmbeddings())
    from app.services.ingestion import load_chunks_from_documents

    chunks = load_chunks_from_documents(
        settings.docs_path, settings.chunk_size_words, settings.chunk_overlap_words
    )
    store.build(chunks)
    store.save()
    return store


@pytest.fixture
def rag_service(settings: Settings, vector_store: PersistentVectorStore) -> RAGService:
    reloaded = PersistentVectorStore(settings, KeywordEmbeddings(), KeywordEmbeddings())
    service = RAGService(
        settings,
        store=reloaded,
        generator=FakeGenerator(),
        conversations=ConversationStore(max_conversations=10, ttl_seconds=3600, max_turns=3),
    )
    return service


@pytest.fixture
def client(settings: Settings, rag_service: RAGService) -> Iterator[TestClient]:
    from app.main import create_app

    app = create_app(settings, rag_service=rag_service)
    with TestClient(app) as test_client:
        yield test_client


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        event_name = None
        data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                import json

                data = json.loads(line[len("data: ") :])
        if event_name is not None:
            events.append((event_name, data or {}))
    return events
