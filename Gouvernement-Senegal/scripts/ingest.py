"""Script d'ingestion hors-ligne : construit et persiste l'index documentaire.

Usage :
    python scripts/ingest.py
    python scripts/ingest.py --force
    python scripts/ingest.py --docs-folder Donnees --index-dir data/index
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.core.logging import setup_logging  # noqa: E402
from app.services.rag import RAGService  # noqa: E402

logger = logging.getLogger("scripts.ingest")


def main() -> int:
    parser = argparse.ArgumentParser(description="Construit l'index FAISS + BM25 du corpus.")
    parser.add_argument("--docs-folder", type=Path, default=None, help="Dossier des PDF (défaut : Donnees)")
    parser.add_argument("--index-dir", type=Path, default=None, help="Dossier de l'index (défaut : data/index)")
    parser.add_argument("--force", action="store_true", help="Reconstruit l'index même s'il est valide")
    args = parser.parse_args()

    settings = get_settings()
    updates: dict = {"auto_build_index": True}
    if args.docs_folder is not None:
        updates["docs_folder"] = args.docs_folder
    if args.index_dir is not None:
        updates["index_dir"] = args.index_dir
    settings = settings.model_copy(update=updates)
    setup_logging(settings.log_level)

    if not settings.google_api_key:
        logger.error("GOOGLE_API_KEY manquante : renseignez-la dans le fichier .env.")
        return 1

    if args.force:
        for name in ("faiss.index", "chunks.json", "manifest.json"):
            (settings.index_path / name).unlink(missing_ok=True)

    service = RAGService(settings)
    asyncio.run(service.initialize())

    if service.ready:
        stats = service.stats()
        logger.info(
            "Index prêt : %d chunks, %d documents -> %s",
            stats["chunks"],
            stats["documents"],
            settings.index_path,
        )
        return 0
    logger.error("Échec de l'ingestion : %s", service.error)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
