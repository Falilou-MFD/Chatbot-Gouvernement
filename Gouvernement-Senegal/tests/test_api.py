import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.rag import RAGService
from tests.conftest import FakeGenerator, parse_sse

QUESTION = "Quel est le budget 2026 du ministère de la Justice ?"


# --- Système ---------------------------------------------------------------

def test_racine_et_health(client: TestClient):
    root = client.get("/")
    assert root.status_code == 200
    assert "en ligne" in root.json()["status"]

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers.get("X-Request-ID")


def test_ready_quand_index_charge(client: TestClient):
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is True
    assert body["documents"] == 2
    assert body["chunks"] > 0
    assert body["embedding_model"] == "gemini-embedding-001"
    assert body["error"] is None


def test_documents_indexes(client: TestClient):
    response = client.get("/api/v1/documents")
    assert response.status_code == 200
    documents = {doc["document"]: doc for doc in response.json()}
    assert set(documents) == {"Budget_2026.pdf", "conseil-des-ministres-7-janvier-2026.pdf"}
    conseil = documents["conseil-des-ministres-7-janvier-2026.pdf"]
    assert conseil["title"] == "Conseil des ministres du 7 janvier 2026"
    assert conseil["date"] == "2026-01-07"
    assert conseil["doc_type"] == "conseil_des_ministres"
    assert conseil["pages"] == 3
    assert documents["Budget_2026.pdf"]["title"] == "Budget 2026"


# --- Conversation ----------------------------------------------------------

def test_chat_reponse_sourcee(client: TestClient, rag_service: RAGService):
    response = client.post("/api/v1/chat", json={"query": QUESTION})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "Réponse de test [1]."
    assert body["conversation_id"]
    assert body["model"] == "gemini-2.5-flash"
    assert body["latency_ms"] >= 0
    assert body["sources"], "La réponse doit contenir des sources"
    source = body["sources"][0]
    assert set(source) == {"index", "title", "document", "page", "snippet", "score"}
    assert source["document"] in {"Budget_2026.pdf", "conseil-des-ministres-7-janvier-2026.pdf"}
    assert "\\" not in source["document"] and "/" not in source["document"]
    assert source["score"] > 0.3
    # Le prompt envoyé au LLM contient bien les extraits numérotés
    messages = rag_service.generator.calls[-1]
    assert "[Source 1]" in messages[-1].content


def test_chat_multitour_transmet_historique(client: TestClient, rag_service: RAGService):
    first = client.post("/api/v1/chat", json={"query": QUESTION})
    assert first.status_code == 200
    conversation_id = first.json()["conversation_id"]

    second = client.post(
        "/api/v1/chat",
        json={"query": "Et pour l'Intérieur ?", "conversation_id": conversation_id},
    )
    assert second.status_code == 200
    assert second.json()["conversation_id"] == conversation_id

    messages = rag_service.generator.calls[-1]
    # system + (user, assistant) historique + question courante = 4 messages
    assert len(messages) == 4
    assert messages[1].content == QUESTION


def test_chat_question_hors_corpus_refus_sans_appel_llm(client: TestClient, rag_service: RAGService):
    calls_before = len(rag_service.generator.calls)
    response = client.post("/api/v1/chat", json={"query": "Quelle est la météo à Dakar demain ?"})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert "Je ne trouve pas cette information" in body["answer"]
    assert len(rag_service.generator.calls) == calls_before


def test_chat_refus_llm_efface_les_sources(client: TestClient, rag_service: RAGService):
    rag_service.generator.answer = "Je ne trouve pas cette information dans les documents disponibles."
    response = client.post("/api/v1/chat", json={"query": QUESTION})
    assert response.status_code == 200
    body = response.json()
    assert "Je ne trouve pas cette information" in body["answer"]
    assert body["sources"] == []


def test_chat_validation_entree(client: TestClient):
    assert client.post("/api/v1/chat", json={"query": ""}).status_code == 422
    assert client.post("/api/v1/chat", json={"query": "   "}).status_code == 422
    assert client.post("/api/v1/chat", json={"query": "x" * 201}).status_code == 422
    assert client.post("/api/v1/chat", json={}).status_code == 422
    assert client.post("/api/v1/chat", json={"query": QUESTION, "conversation_id": "a" * 65}).status_code == 422


def test_chat_erreur_generation_renvoie_502(settings: Settings, rag_service: RAGService, client: TestClient):
    rag_service.generator.fail = True
    response = client.post("/api/v1/chat", json={"query": QUESTION})
    assert response.status_code == 502
    assert "indisponible" in response.json()["detail"]


def test_cors_pour_le_front(client: TestClient):
    response = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"

    preflight = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code in (200, 204)
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"


# --- Streaming -------------------------------------------------------------

def test_stream_sse(client: TestClient):
    response = client.post("/api/v1/chat/stream", json={"query": QUESTION})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert names[-1] == "done"
    assert names.count("token") == 2

    sources_event = events[0][1]
    assert sources_event["sources"] and sources_event["conversation_id"]
    done_event = events[-1][1]
    assert done_event["answer"] == "Réponse de test [1]."
    assert done_event["conversation_id"] == sources_event["conversation_id"]
    tokens = "".join(data["text"] for name, data in events if name == "token")
    assert tokens == "Réponse de test [1]."


def test_stream_question_hors_corpus(client: TestClient):
    response = client.post("/api/v1/chat/stream", json={"query": "Quelle est la météo à Dakar demain ?"})
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[0] == ("sources", {"sources": [], "conversation_id": events[0][1]["conversation_id"]})
    assert events[-1][0] == "done"
    assert events[-1][1]["sources"] == []


def test_stream_refus_llm_efface_les_sources(client: TestClient, rag_service: RAGService):
    rag_service.generator.stream_parts = ("Je ne trouve pas cette information", " dans les documents disponibles.")
    response = client.post("/api/v1/chat/stream", json={"query": QUESTION})
    assert response.status_code == 200
    events = parse_sse(response.text)
    done = events[-1][1]
    assert done["answer"] == "Je ne trouve pas cette information dans les documents disponibles."
    assert done["sources"] == []


def test_stream_erreur_generation_envoie_evenement_error(client: TestClient, rag_service: RAGService):
    rag_service.generator.fail = True
    response = client.post("/api/v1/chat/stream", json={"query": QUESTION})
    assert response.status_code == 200
    events = parse_sse(response.text)
    assert events[-1][0] == "error"
    assert "indisponible" in events[-1][1]["detail"]


# --- Service non prêt ------------------------------------------------------

@pytest.fixture
def not_ready_client(tmp_path, docs_folder):
    settings = Settings(
        google_api_key="",
        docs_folder=docs_folder,
        index_dir=tmp_path / "absent-index",
        auto_build_index=False,
        cors_origins="http://localhost:5173",
    )
    service = RAGService(settings)
    app = create_app(settings, rag_service=service)
    with TestClient(app) as test_client:
        yield test_client


def test_service_non_pret(not_ready_client: TestClient):
    ready = not_ready_client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["ready"] is False
    assert ready.json()["error"]

    chat = not_ready_client.post("/api/v1/chat", json={"query": QUESTION})
    assert chat.status_code == 503

    stream = not_ready_client.post("/api/v1/chat/stream", json={"query": QUESTION})
    assert stream.status_code == 503

    assert not_ready_client.get("/api/v1/documents").json() == []
    assert not_ready_client.get("/health").status_code == 200
