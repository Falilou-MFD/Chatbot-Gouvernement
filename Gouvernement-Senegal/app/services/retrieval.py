"""Recherche hybride (dense FAISS + lexicale BM25) avec fusion RRF et index persistant."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from app.core.config import Settings
from app.services.ingestion import Chunk, documents_fingerprint

logger = logging.getLogger(__name__)

INDEX_FILENAME = "faiss.index"
CHUNKS_FILENAME = "chunks.json"
MANIFEST_FILENAME = "manifest.json"

_TOKEN_RE = re.compile(r"[a-zàâäéèêëîïôöùûüç0-9]+", re.IGNORECASE)

FRENCH_STOPWORDS = frozenset(
    {
        "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "à", "au", "aux",
        "est", "sont", "que", "qui", "quoi", "pour", "dans", "sur", "par", "avec", "ce",
        "cette", "ces", "il", "elle", "ils", "elles", "se", "sa", "son", "ses", "ne",
        "pas", "plus", "ou", "où", "mais", "comme", "ont", "leur", "leurs", "nous",
        "vous", "je", "tu", "mon", "ma", "mes", "auquel", "duquel", "dont", "quel",
        "quelle", "quels", "quelles", "comment", "combien", "quand", "au", "aux",
        "d", "l", "s", "n", "y", "a", "été", "être", "avoir", "fait", "faire",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenisation simple adaptée au français (minuscules, accents conservés, stopwords retirés)."""
    return [token for token in _TOKEN_RE.findall(text.lower()) if len(token) > 1 and token not in FRENCH_STOPWORDS]


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[str, float]]:
    """Fusionne plusieurs classements (listes d'identifiants triés) par Reciprocal Rank Fusion."""
    scores: dict[str, float] = defaultdict(float)
    for index, ranking in enumerate(rankings):
        weight = weights[index] if weights is not None else 1.0
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] += weight / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def build_search_query(query: str, history: Iterable[tuple[str, str]]) -> str:
    """Réécrit une question courte/anaphorique en la contextualisant avec la question précédente."""
    previous_questions = [content for role, content in history if role == "user"]
    if not previous_questions:
        return query
    if len(query.split()) <= 6:
        return f"{previous_questions[-1]} {query}"
    return query


@dataclass
class RetrievedChunk:
    chunk: Chunk
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0


class PersistentVectorStore:
    """Index FAISS (similarité cosinus) + index BM25 + persistance disque."""

    def __init__(
        self,
        settings: Settings,
        document_embeddings: Embeddings,
        query_embeddings: Embeddings,
    ) -> None:
        self.settings = settings
        self.document_embeddings = document_embeddings
        self.query_embeddings = query_embeddings
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.chunk_by_id: dict[str, Chunk] = {}
        self.bm25: BM25Okapi | None = None
        self.bm25_tokens: list[list[str]] = []
        self.created_at: str | None = None

    # --- Cycle de vie -----------------------------------------------------
    def is_loaded(self) -> bool:
        return self.index is not None and bool(self.chunks)

    def _set_index(self, index: faiss.Index, chunks: list[Chunk]) -> None:
        self.index = index
        self.chunks = chunks
        self.chunk_by_id = {chunk.id: chunk for chunk in chunks}
        self.bm25_tokens = [tokenize(chunk.index_text) for chunk in chunks]
        self.bm25 = BM25Okapi(self.bm25_tokens) if any(self.bm25_tokens) else None

    @staticmethod
    def _parse_retry_delay(message: str) -> float | None:
        """Extrait le délai de retry conseillé par l'API Gemini (ex. « retry in 16.6s » ou 'retryDelay': '16s')."""
        match = re.search(r"retry in ([\d.]+)s", message, flags=re.IGNORECASE)
        if match:
            return float(match.group(1))
        match = re.search(r"['\"]retryDelay['\"]:\s*['\"](\d+(?:\.\d+)?)s['\"]", message)
        if match:
            return float(match.group(1))
        return None

    def _embed_batch_with_retry(self, batch: list[str], start: int, total: int) -> list[list[float]]:
        """Encode un lot de chunks, avec backoff/rétry si le quota ou le débit est dépassé."""
        settings = self.settings
        max_attempts = max(1, settings.embedding_max_retries + 1)
        for attempt in range(1, max_attempts + 1):
            try:
                return self.document_embeddings.embed_documents(batch)
            except Exception as exc:
                message = str(exc)
                transient = any(
                    token in message
                    for token in ("RESOURCE_EXHAUSTED", "429", "Quota exceeded", "rate limit", "UNAVAILABLE", "503")
                )
                if not transient or attempt >= max_attempts:
                    raise
                delay = self._parse_retry_delay(message)
                if delay is None:
                    delay = settings.embedding_retry_base_delay_seconds * (2 ** (attempt - 1))
                delay = min(max(delay + 0.5, 0.5), 120.0)
                logger.warning(
                    "Quota/débit embeddings dépassé (lot %d-%d/%d, tentative %d/%d) : nouvel essai dans %.1f s.",
                    start + 1,
                    start + len(batch),
                    total,
                    attempt,
                    max_attempts,
                    delay,
                )
                time.sleep(delay)
        raise RuntimeError("Échec de l'encodage des embeddings après plusieurs tentatives.")

    def build(self, chunks: list[Chunk], progress_callback=None) -> None:
        """Encode les chunks par lots et construit les index FAISS + BM25."""
        if not chunks:
            raise ValueError("Impossible de construire l'index : aucun chunk fourni.")
        texts = [chunk.index_text for chunk in chunks]
        batch_size = max(1, self.settings.embedding_batch_size)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vectors.extend(self._embed_batch_with_retry(batch, start, len(texts)))
            if progress_callback is not None:
                progress_callback(min(start + batch_size, len(texts)), len(texts))
        matrix = np.asarray(vectors, dtype="float32")
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("Vecteurs d'embeddings invalides.")
        faiss.normalize_L2(matrix)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self._set_index(index, chunks)

    def save(self) -> Path:
        """Sauvegarde l'index FAISS, les chunks et le manifeste dans settings.index_path."""
        if self.index is None:
            raise RuntimeError("Aucun index à sauvegarder.")
        directory = self.settings.index_path
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILENAME))
        (directory / CHUNKS_FILENAME).write_text(
            json.dumps([chunk.to_dict() for chunk in self.chunks], ensure_ascii=False),
            encoding="utf-8",
        )
        manifest = {
            "embedding_model": self.settings.embedding_model,
            "embedding_output_dimensionality": self.settings.embedding_output_dimensionality,
            "chunk_size_words": self.settings.chunk_size_words,
            "chunk_overlap_words": self.settings.chunk_overlap_words,
            "chunks": len(self.chunks),
            "documents": len({chunk.source for chunk in self.chunks}),
            "docs_fingerprint": documents_fingerprint(self.settings.docs_path),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        (directory / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.created_at = manifest["created_at"]
        return directory

    def _check_manifest(self, manifest: dict) -> str | None:
        """Retourne un motif d'incompatibilité, ou None si l'index est utilisable."""
        if manifest.get("embedding_model") != self.settings.embedding_model:
            return (
                f"index construit avec {manifest.get('embedding_model')!r}, "
                f"modèle courant {self.settings.embedding_model!r}"
            )
        if manifest.get("embedding_output_dimensionality") != self.settings.embedding_output_dimensionality:
            return "dimension d'embeddings différente"
        if (
            manifest.get("chunk_size_words") != self.settings.chunk_size_words
            or manifest.get("chunk_overlap_words") != self.settings.chunk_overlap_words
        ):
            return "paramètres de découpage différents"
        current_fingerprint = documents_fingerprint(self.settings.docs_path)
        if current_fingerprint and manifest.get("docs_fingerprint") not in (None, current_fingerprint):
            return "le corpus de documents a changé depuis la construction de l'index"
        return None

    def load(self) -> bool:
        """Charge l'index persisté s'il est compatible avec la configuration courante."""
        directory = self.settings.index_path
        index_path = directory / INDEX_FILENAME
        chunks_path = directory / CHUNKS_FILENAME
        manifest_path = directory / MANIFEST_FILENAME
        if not (index_path.exists() and chunks_path.exists() and manifest_path.exists()):
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Manifeste d'index illisible : reconstruction nécessaire.")
            return False
        reason = self._check_manifest(manifest)
        if reason:
            logger.warning("Index ignoré (%s) : reconstruction nécessaire.", reason)
            return False
        try:
            index = faiss.read_index(str(index_path))
            chunks = [Chunk.from_dict(item) for item in json.loads(chunks_path.read_text(encoding="utf-8"))]
        except Exception:
            logger.exception("Impossible de charger l'index persisté.")
            return False
        if index.ntotal != len(chunks) or not chunks:
            logger.warning("Index incohérent (ntotal=%s, chunks=%s) : reconstruction.", index.ntotal, len(chunks))
            return False
        self._set_index(index, chunks)
        self.created_at = manifest.get("created_at")
        return True

    # --- Recherche --------------------------------------------------------
    def _embed_query(self, query: str) -> np.ndarray:
        vector = np.asarray([self.query_embeddings.embed_query(query)], dtype="float32")
        faiss.normalize_L2(vector)
        return vector

    def search_dense(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Recherche vectorielle : retourne [(chunk, similarité cosinus)] triée par pertinence."""
        if not self.is_loaded() or self.index is None:
            return []
        k = min(k, len(self.chunks))
        if k <= 0:
            return []
        scores, indices = self.index.search(self._embed_query(query), k)
        results: list[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.chunks[int(idx)], float(score)))
        return results

    def search_bm25(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """Recherche lexicale BM25 : retourne [(chunk, score)] pour les documents ayant un score > 0."""
        if self.bm25 is None:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(
            ((idx, float(score)) for idx, score in enumerate(scores) if score > 0),
            key=lambda pair: (-pair[1], pair[0]),
        )[:k]
        return [(self.chunks[idx], score) for idx, score in ranked]

    def search(self, query: str) -> list[RetrievedChunk]:
        """Recherche hybride : dense (avec seuil de pertinence) + BM25, fusionnés par RRF."""
        settings = self.settings
        dense_results = self.search_dense(query, settings.top_k_dense)
        if not dense_results:
            return []
        best_dense = dense_results[0][1]
        if best_dense < settings.min_relevance_score:
            logger.info(
                "Question jugée hors corpus (meilleur score cosinus %.3f < seuil %.3f).",
                best_dense,
                settings.min_relevance_score,
            )
            return []

        bm25_results = self.search_bm25(query, settings.top_k_bm25)
        dense_scores = {chunk.id: score for chunk, score in dense_results}
        bm25_scores = {chunk.id: score for chunk, score in bm25_results}

        fused = reciprocal_rank_fusion(
            [
                [chunk.id for chunk, _ in dense_results],
                [chunk.id for chunk, _ in bm25_results],
            ],
            k=settings.rrf_k,
            weights=[1.0, 0.5],
        )
        results: list[RetrievedChunk] = []
        for chunk_id, rrf_score in fused[: settings.top_k_final]:
            chunk = self.chunk_by_id[chunk_id]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    dense_score=dense_scores.get(chunk_id),
                    bm25_score=bm25_scores.get(chunk_id),
                    rrf_score=rrf_score,
                )
            )
        return results
