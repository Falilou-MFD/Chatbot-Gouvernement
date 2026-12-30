"""CLI simple pour poser une question au service RAG (sans passer par HTTP).

Usage :
    python scripts/ask.py "Quelles sont les décisions du conseil des ministres du 7 janvier 2026 ?"
    python scripts/ask.py --stream "Quel est le budget 2026 du ministère de la Justice ?"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.services.rag import RAGService  # noqa: E402


async def run(question: str, stream: bool, conversation_id: str | None) -> int:
    settings = get_settings()
    setup_logging(settings.log_level)
    service = RAGService(settings)
    await service.initialize()
    if not service.ready:
        print(f"Service indisponible : {service.error}", file=sys.stderr)
        return 1

    if not stream:
        response = await service.answer(question, conversation_id)
        print(response.answer)
        if response.sources:
            print("\nSources :")
            for source in response.sources:
                print(f"  [{source.index}] {source.title}, page {source.page} ({source.document}) — score {source.score}")
        else:
            print("\nSources : aucune")
        return 0

    async for event in service.stream(question, conversation_id):
        if event["event"] == "token":
            print(event["data"]["text"], end="", flush=True)
        elif event["event"] == "sources":
            sources = event["data"]["sources"]
            if sources:
                print("Sources :", ", ".join(f"[{s['index']}] {s['title']} p.{s['page']}" for s in sources))
                print("-" * 40)
    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Poser une question au RAG en ligne de commande.")
    parser.add_argument("question", help="Question à poser")
    parser.add_argument("--stream", action="store_true", help="Affiche la réponse au fil de l'eau")
    parser.add_argument("--conversation-id", default=None, help="Identifiant de conversation (multi-tour)")
    args = parser.parse_args()
    return asyncio.run(run(args.question, args.stream, args.conversation_id))


if __name__ == "__main__":
    raise SystemExit(main())
