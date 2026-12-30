from pathlib import Path

import pytest

from app.core.config import Settings
from app.services.retrieval import (
    PersistentVectorStore,
    build_search_query,
    reciprocal_rank_fusion,
    tokenize,
)
from tests.conftest import KeywordEmbeddings


def test_tokenize_retire_stopwords_et_garde_accents():
    tokens = tokenize("Quel est le budget du ministère de l'Intérieur ?")
    assert "budget" in tokens
    assert "ministère" in tokens
    assert "intérieur" in tokens
    assert "le" not in tokens and "du" not in tokens


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a"]], k=60)
    scores = dict(fused)
    assert fused[0][0] in {"a", "c"}
    # "a" est présent dans les deux classements → meilleur score que "b" (un seul classement)
    assert scores["a"] > scores["b"]
    assert fused[0][0] == "a"


def test_reciprocal_rank_fusion_ponderation():
    fused = dict(reciprocal_rank_fusion([["a"], ["b"]], k=60, weights=[2.0, 1.0]))
    assert fused["a"] > fused["b"]


def test_build_search_query_sans_historique():
    assert build_search_query("Quel est le budget 2026 ?", []) == "Quel est le budget 2026 ?"


def test_build_search_query_contextualise_question_courte():
    history = [
        ("user", "Quel est le budget du ministère de la Justice ?"),
        ("assistant", "Il est de 81 milliards FCFA [1]."),
    ]
    rewritten = build_search_query("Et pour l'Intérieur ?", history)
    assert "Justice" in rewritten
    assert "l'Intérieur" in rewritten


def test_build_search_query_garde_question_longue():
    history = [("user", "Question précédente"), ("assistant", "Réponse")]
    question = "Quelles sont les décisions prises lors du dernier conseil des ministres de janvier 2026 ?"
    assert build_search_query(question, history) == question


def test_store_build_search_save_load(settings: Settings, vector_store: PersistentVectorStore):
    assert vector_store.is_loaded()
    assert len(vector_store.chunks) > 0
    results = vector_store.search("Quel est le budget 2026 du ministère de la Justice ?")
    assert results
    top = results[0]
    assert "budget" in top.chunk.index_text.lower()
    assert top.dense_score is not None and top.dense_score > 0.3

    reloaded = PersistentVectorStore(settings, KeywordEmbeddings(), KeywordEmbeddings())
    assert reloaded.load() is True
    assert [c.id for c in reloaded.chunks] == [c.id for c in vector_store.chunks]
    results2 = reloaded.search("Quel est le budget 2026 du ministère de la Justice ?")
    assert results2[0].chunk.id == top.chunk.id


def test_store_seuil_de_pertinence_question_hors_corpus(settings: Settings, vector_store: PersistentVectorStore):
    assert vector_store.search("Quelle est la météo à Dakar demain ?") == []


def test_store_recherche_bm25(settings: Settings, vector_store: PersistentVectorStore):
    results = vector_store.search_bm25("Sécurité publique Intérieur", 5)
    assert results
    assert "Sécurité" in results[0][0].content or "Sécurité" in results[0][0].index_text


def test_store_index_invalide_si_modele_change(tmp_path: Path, docs_folder: Path):
    from app.services.ingestion import load_chunks_from_documents

    base = Settings(
        google_api_key="test",
        docs_folder=docs_folder,
        index_dir=tmp_path / "index",
        chunk_size_words=30,
        chunk_overlap_words=8,
    )
    store = PersistentVectorStore(base, KeywordEmbeddings(), KeywordEmbeddings())
    store.build(load_chunks_from_documents(docs_folder, 30, 8))
    store.save()

    other_settings = base.model_copy(update={"embedding_model": "un-autre-modele"})
    other_store = PersistentVectorStore(other_settings, KeywordEmbeddings(), KeywordEmbeddings())
    assert other_store.load() is False


def test_store_index_invalide_si_corpus_modifie(settings: Settings, vector_store: PersistentVectorStore, docs_folder: Path):
    from tests.conftest import write_pdf

    write_pdf(docs_folder / "nouveau-document.pdf", ["Un nouveau document officiel ajouté au corpus."])
    reloaded = PersistentVectorStore(settings, KeywordEmbeddings(), KeywordEmbeddings())
    assert reloaded.load() is False


class FlakyEmbeddings(KeywordEmbeddings):
    """Simule un dépassement de quota (429) sur le premier appel."""

    def __init__(self, error: str = "429 RESOURCE_EXHAUSTED: quota exceeded, retry in 0.01s", fail_always: bool = False):
        self.error = error
        self.fail_always = fail_always
        self.calls = 0
        self.batch_sizes: list[int] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.batch_sizes.append(len(texts))
        if self.fail_always or self.calls == 1:
            raise RuntimeError(self.error)
        return super().embed_documents(texts)


def test_build_par_lots_avec_retry_sur_quota(tmp_path: Path, docs_folder: Path):
    from app.services.ingestion import load_chunks_from_documents

    settings = Settings(
        google_api_key="test",
        docs_folder=docs_folder,
        index_dir=tmp_path / "index",
        chunk_size_words=30,
        chunk_overlap_words=8,
        embedding_batch_size=2,
        embedding_max_retries=2,
    )
    chunks = load_chunks_from_documents(docs_folder, 30, 8)
    assert len(chunks) > 2
    embeddings = FlakyEmbeddings()
    store = PersistentVectorStore(settings, embeddings, KeywordEmbeddings())
    progress: list[tuple[int, int]] = []
    store.build(chunks, progress_callback=lambda done, total: progress.append((done, total)))

    assert store.is_loaded()
    assert max(embeddings.batch_sizes) <= 2
    assert embeddings.calls >= len(chunks) // 2 + 1  # 1 échec simulé + un appel par lot
    assert progress[-1] == (len(chunks), len(chunks))


def test_build_erreur_non_transitoire_non_retentee(tmp_path: Path, docs_folder: Path):
    from app.services.ingestion import load_chunks_from_documents

    settings = Settings(
        google_api_key="test",
        docs_folder=docs_folder,
        index_dir=tmp_path / "index",
        chunk_size_words=30,
        chunk_overlap_words=8,
        embedding_batch_size=4,
        embedding_max_retries=3,
    )
    chunks = load_chunks_from_documents(docs_folder, 30, 8)
    embeddings = FlakyEmbeddings(error="Entrée invalide", fail_always=True)
    store = PersistentVectorStore(settings, embeddings, KeywordEmbeddings())
    with pytest.raises(RuntimeError, match="Entrée invalide"):
        store.build(chunks)
    assert embeddings.calls == 1
