from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.services.generation import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    build_context,
    build_messages,
    build_sources,
    extract_cited_indices,
    is_refusal,
)
from app.services.ingestion import Chunk
from app.services.retrieval import RetrievedChunk


def _retrieved(count: int = 2) -> list[RetrievedChunk]:
    items = []
    for index in range(1, count + 1):
        chunk = Chunk(
            id=f"doc{index}::p{index}::c0",
            content=f"Contenu du chunk {index} avec des informations importantes.",
            index_text=f"Titre {index} — page {index}\nContenu du chunk {index}",
            source=f"doc{index}.pdf",
            title=f"Titre {index}",
            doc_type="document",
            date=None,
            page=index,
        )
        items.append(RetrievedChunk(chunk=chunk, dense_score=0.8 - index * 0.05, rrf_score=0.03))
    return items


def test_build_context_numérote_les_sources():
    context = build_context(_retrieved(2))
    assert "[Source 1] Titre 1 — page 1 (fichier : doc1.pdf)" in context
    assert "[Source 2] Titre 2 — page 2 (fichier : doc2.pdf)" in context
    assert "informations importantes" in context


def test_build_messages_structure_et_historique():
    retrieved = _retrieved(2)
    history = [
        ("user", "Question précédente ?"),
        ("assistant", "Réponse précédente [1]."),
    ]
    messages = build_messages("Question actuelle ?", retrieved, history, max_history_turns=6)
    assert isinstance(messages[0], SystemMessage)
    assert messages[0].content == SYSTEM_PROMPT
    assert isinstance(messages[1], HumanMessage) and messages[1].content == "Question précédente ?"
    assert isinstance(messages[2], AIMessage) and messages[2].content == "Réponse précédente [1]."
    last = messages[-1]
    assert isinstance(last, HumanMessage)
    assert "[Source 1]" in last.content
    assert "Question : Question actuelle ?" in last.content
    assert "uniquement à partir des extraits" in SYSTEM_PROMPT.lower()
    assert "citation" in SYSTEM_PROMPT.lower()


def test_build_messages_tronque_historique():
    history = []
    for i in range(10):
        history.append(("user", f"question {i}"))
        history.append(("assistant", f"réponse {i}"))
    messages = build_messages("Question ?", _retrieved(1), history, max_history_turns=2)
    # 1 system + 4 messages d'historique + 1 question
    assert len(messages) == 6
    assert messages[1].content == "question 8"


def test_build_sources_sans_chemin_serveur_et_snippet_tronque():
    retrieved = _retrieved(2)
    retrieved[0].chunk.content = "mot " * 200
    sources = build_sources(retrieved)
    assert [source.index for source in sources] == [1, 2]
    assert sources[0].document == "doc1.pdf"
    assert "/" not in sources[0].document and "\\" not in sources[0].document
    assert len(sources[0].snippet) <= 280
    assert sources[0].snippet.endswith("…")
    assert sources[0].score == round(0.75, 4)


def test_extract_cited_indices():
    assert extract_cited_indices("Le budget est de 81 milliards [1]. Voir aussi [2] et [1].") == [1, 2]
    assert extract_cited_indices("Aucune citation.") == []


def test_is_refusal():
    assert is_refusal("Je ne trouve pas cette information dans les documents disponibles.")
    assert is_refusal("je ne trouve pas cette information.")
    assert not is_refusal("Le budget 2026 du ministère de la Justice est de 81 milliards FCFA [1].")


def test_message_de_refus_mentionne_les_erreurs_possibles():
    assert "documents disponibles" in REFUSAL_MESSAGE
    assert "erreurs" in REFUSAL_MESSAGE
