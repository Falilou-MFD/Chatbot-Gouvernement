"""Métriques d'évaluation du retrieval (Recall@k, MRR) pour le harnais d'évaluation."""

from __future__ import annotations

from statistics import mean


def first_relevant_rank(ranked_relevant: list[bool]) -> int | None:
    """Position (1-based) du premier élément pertinent, ou None."""
    for index, is_relevant in enumerate(ranked_relevant, start=1):
        if is_relevant:
            return index
    return None


def retrieval_metrics(ranked_relevant: list[bool], ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    """Calcule Recall@k et MRR pour une question à partir des drapeaux de pertinence ordonnés."""
    rank = first_relevant_rank(ranked_relevant)
    metrics: dict[str, float] = {}
    for k in ks:
        metrics[f"recall@{k}"] = 1.0 if rank is not None and rank <= k else 0.0
    metrics["mrr"] = 1.0 / rank if rank is not None else 0.0
    return metrics


def aggregate_metrics(per_question: list[dict[str, float]]) -> dict[str, float]:
    """Moyenne les métriques sur l'ensemble des questions."""
    if not per_question:
        return {}
    keys = per_question[0].keys()
    return {key: round(mean(metrics[key] for metrics in per_question), 4) for key in keys}


def is_relevant_chunk(
    document: str, content: str, expected_document: str, evidence_keywords: list[str]
) -> bool:
    """Un chunk est pertinent s'il provient du bon document et contient au moins un mot-clé de preuve."""
    if document != expected_document:
        return False
    if not evidence_keywords:
        return True
    lowered = content.lower()
    return any(keyword.lower() in lowered for keyword in evidence_keywords)
