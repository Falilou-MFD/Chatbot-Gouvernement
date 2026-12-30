"""Harnais d'évaluation du retrieval sur un jeu de questions de référence (golden set).

Prérequis : index construit (python scripts/ingest.py) et clé API valide (embeddings de requête).

Usage :
    python scripts/evaluate.py
    python scripts/evaluate.py --golden-set eval/golden_set.json --ks 1,3,5
    python scripts/evaluate.py --show-failures
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.services.evaluation import (  # noqa: E402
    aggregate_metrics,
    is_relevant_chunk,
    retrieval_metrics,
)
from app.services.rag import RAGService  # noqa: E402

DEFAULT_GOLDEN_SET = PROJECT_ROOT / "eval" / "golden_set.json"


async def run(args) -> int:
    settings = get_settings()
    if args.index_dir is not None:
        settings = settings.model_copy(update={"index_dir": args.index_dir})
    setup_logging(settings.log_level)

    if not settings.google_api_key:
        print("GOOGLE_API_KEY manquante (.env).", file=sys.stderr)
        return 1

    golden = json.loads(Path(args.golden_set).read_text(encoding="utf-8"))
    items = golden["items"] if isinstance(golden, dict) else golden
    ks = tuple(int(k) for k in args.ks.split(","))
    max_k = max(max(ks), settings.top_k_final)

    service = RAGService(settings)
    await service.initialize()
    if not service.ready or service.store is None:
        print(f"Index indisponible : {service.error}", file=sys.stderr)
        return 1

    # On récupère top_k_final chunks pour chaque question ; on évalue aussi Recall@k pour k > top_k_final si besoin.
    service.settings = settings.model_copy(update={"top_k_final": max_k})
    service.store.settings = service.settings

    per_question: list[dict[str, float]] = []
    failures: list[str] = []
    for item in items:
        retrieved = await asyncio.to_thread(service.store.search, item["question"])
        ranked_relevant = [
            is_relevant_chunk(
                r.chunk.source, r.chunk.content, item["expected_document"], item.get("evidence_keywords", [])
            )
            for r in retrieved[:max_k]
        ]
        metrics = retrieval_metrics(ranked_relevant, ks)
        per_question.append(metrics)
        first_rank = next((i for i, flag in enumerate(ranked_relevant, start=1) if flag), None)
        status = f"OK (rang {first_rank})" if first_rank else "ECHEC"
        print(f"{status:16s} | {item['id']:>3} | {item['question']}")
        if not first_rank:
            failures.append(item["id"])
            if args.show_failures:
                found = [f"{r.chunk.source} (p.{r.chunk.page}, score {r.dense_score:.3f})" for r in retrieved[:max_k]]
                print(f"                  récupéré : {found or 'aucun chunk (seuil de pertinence)'}")

    summary = aggregate_metrics(per_question)
    ood_questions = golden.get("out_of_domain_questions", []) if isinstance(golden, dict) else []
    ood_refused = 0
    if ood_questions:
        print("\n=== Questions hors domaine (doivent être rejetées par le seuil) ===")
        for question in ood_questions:
            retrieved = await asyncio.to_thread(service.store.search, question)
            refused = not retrieved
            ood_refused += int(refused)
            label = "REJET OK" if refused else f"REPONDU ({len(retrieved)} chunks)"
            print(f"{label:22s} | {question}")
        summary["ood_rejection_rate"] = round(ood_refused / len(ood_questions), 4)

    print("\n=== Résumé ===")
    for key, value in summary.items():
        print(f"{key:20s}: {value:.4f}")
    print(f"questions            : {len(items)} (échecs : {len(failures)})")
    if ood_questions:
        print(f"hors-domaine rejetés : {ood_refused}/{len(ood_questions)}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"summary": summary, "per_question": per_question, "failures": failures}, indent=2),
            encoding="utf-8",
        )
        print(f"Détails écrits dans {args.json_out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Évalue le retrieval sur le golden set.")
    parser.add_argument("--golden-set", default=str(DEFAULT_GOLDEN_SET))
    parser.add_argument("--ks", default="1,3,5", help="Valeurs de k séparées par des virgules")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--show-failures", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
