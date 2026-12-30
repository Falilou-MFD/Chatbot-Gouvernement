from app.services.evaluation import (
    aggregate_metrics,
    first_relevant_rank,
    is_relevant_chunk,
    retrieval_metrics,
)


def test_first_relevant_rank():
    assert first_relevant_rank([False, True, False]) == 2
    assert first_relevant_rank([False, False]) is None


def test_retrieval_metrics():
    metrics = retrieval_metrics([False, False, True, False], ks=(1, 3, 5))
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr"] == 1 / 3


def test_retrieval_metrics_sans_resultat():
    metrics = retrieval_metrics([], ks=(1, 3))
    assert metrics == {"recall@1": 0.0, "recall@3": 0.0, "mrr": 0.0}


def test_aggregate_metrics():
    per_question = [
        {"recall@1": 1.0, "mrr": 1.0},
        {"recall@1": 0.0, "mrr": 0.5},
    ]
    assert aggregate_metrics(per_question) == {"recall@1": 0.5, "mrr": 0.75}
    assert aggregate_metrics([]) == {}


def test_is_relevant_chunk():
    assert is_relevant_chunk("Budget_2026.pdf", "Le budget 2026...", "Budget_2026.pdf", ["budget 2026"])
    assert not is_relevant_chunk("autre.pdf", "Le budget 2026...", "Budget_2026.pdf", ["budget 2026"])
    assert not is_relevant_chunk("Budget_2026.pdf", "Texte sans mot clé", "Budget_2026.pdf", ["justice"])
    assert is_relevant_chunk("Budget_2026.pdf", "Texte", "Budget_2026.pdf", [])
