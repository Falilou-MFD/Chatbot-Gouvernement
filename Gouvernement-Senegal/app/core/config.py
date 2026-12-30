"""Configuration de l'application (variables d'environnement / fichier .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Racine du projet : Gouvernement-Senegal/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application ---
    app_name: str = "RAG Gouvernement Sénégal"
    app_version: str = "2.0.0"
    log_level: str = "INFO"

    # --- Modèles Google Gemini ---
    google_api_key: str = ""
    llm_model: str = "gemini-2.5-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_task_type_document: str = "RETRIEVAL_DOCUMENT"
    embedding_task_type_query: str = "RETRIEVAL_QUERY"
    # Réduction optionnelle de la dimension (768, 1536 ou 3072). None = défaut du modèle.
    embedding_output_dimensionality: int | None = None
    temperature: float = 0.0

    # --- Données & index ---
    docs_folder: Path = Path("Donnees")
    index_dir: Path = Path("data/index")
    auto_build_index: bool = True

    # --- Embeddings (lot + retry en cas de quota) ---
    embedding_batch_size: int = 16
    embedding_max_retries: int = 5
    embedding_retry_base_delay_seconds: float = 5.0

    # --- Découpage ---
    chunk_size_words: int = 300
    chunk_overlap_words: int = 45

    # --- Retrieval hybride ---
    top_k_dense: int = 8
    top_k_bm25: int = 8
    top_k_final: int = 5
    # Calibré pour gemini-embedding-001 : golden set ≥ 0.765, hors-domaine ≤ 0.726 (cf. scripts/evaluate.py).
    min_relevance_score: float = 0.74
    rrf_k: int = 60

    # --- API / conversations ---
    max_query_length: int = 1000
    max_history_turns: int = 6
    max_conversations: int = 500
    conversation_ttl_seconds: int = 3600
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:3000,http://127.0.0.1:3000"
    )

    @property
    def docs_path(self) -> Path:
        return self._resolve(self.docs_folder)

    @property
    def index_path(self) -> Path:
        return self._resolve(self.index_dir)

    def _resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
