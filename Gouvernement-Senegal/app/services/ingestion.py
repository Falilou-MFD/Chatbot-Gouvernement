"""Ingestion du corpus PDF : extraction, nettoyage, découpage en chunks."""

from __future__ import annotations

import hashlib
import logging
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.services.metadata import parse_document_info

logger = logging.getLogger(__name__)

_PAGE_NUMBER_RE = re.compile(r"^(?:page\s*)?\d{1,4}$", re.IGNORECASE)


@dataclass
class Chunk:
    """Unité indexée du corpus."""

    id: str
    content: str  # texte brut du chunk (affiché dans les sources)
    index_text: str  # texte enrichi (titre + page + contenu) envoyé aux embeddings
    source: str  # nom du fichier (jamais de chemin absolu)
    title: str
    doc_type: str
    date: str | None
    page: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


def word_count(text: str) -> int:
    return len(text.split())


def normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _normalize_key(line: str) -> str:
    return normalize_line(line).casefold()


def find_boilerplate(pages: list[str]) -> set[str]:
    """Détecte les lignes répétées sur au moins la moitié des pages (en-têtes/pieds)."""
    if len(pages) < 3:
        return set()
    counts: Counter[str] = Counter()
    for text in pages:
        seen = set()
        for raw_line in text.splitlines():
            line = normalize_line(raw_line)
            if len(line) < 15:
                continue
            seen.add(line)
        counts.update(seen)
    threshold = max(2, math.ceil(len(pages) * 0.5))
    return {_normalize_key(line) for line, count in counts.items() if count >= threshold}


def clean_page_text(text: str, boilerplate: set[str]) -> str:
    """Supprime en-têtes/pieds répétitifs, numéros de page et espaces superflus.

    ``boilerplate`` contient des clés normalisées (minuscules, espaces réduits).
    """
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = normalize_line(raw_line)
        if not line:
            continue
        if _normalize_key(line) in boilerplate:
            continue
        if _PAGE_NUMBER_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Retourne [(numéro_de_page, texte)] pour un PDF."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(str(pdf_path)) as document:
        for number, page in enumerate(document, start=1):
            pages.append((number, page.get_text("text") or ""))
    return pages


def make_splitter(chunk_size_words: int, chunk_overlap_words: int) -> RecursiveCharacterTextSplitter:
    """Découpage récursif approximant les tokens via le nombre de mots (1 mot ≈ 1,3 token en français)."""
    overlap = min(chunk_overlap_words, max(0, chunk_size_words - 1))
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size_words,
        chunk_overlap=overlap,
        length_function=word_count,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
    )


def chunks_for_pdf(
    pdf_path: Path, chunk_size_words: int, chunk_overlap_words: int
) -> list[Chunk]:
    """Extrait, nettoie et découpe un PDF en chunks contextualisés."""
    source = pdf_path.name
    info = parse_document_info(source)
    pages = extract_pdf_pages(pdf_path)
    raw_texts = [text for _, text in pages]
    boilerplate = find_boilerplate(raw_texts)
    splitter = make_splitter(chunk_size_words, chunk_overlap_words)

    chunks: list[Chunk] = []
    for page_number, raw_text in pages:
        cleaned = clean_page_text(raw_text, boilerplate)
        if word_count(cleaned) < 5:
            continue
        for index, part in enumerate(splitter.split_text(cleaned)):
            content = part.strip()
            if not content:
                continue
            index_text = f"{info.title} — page {page_number}\n{content}"
            chunks.append(
                Chunk(
                    id=f"{source}::p{page_number}::c{index}",
                    content=content,
                    index_text=index_text,
                    source=source,
                    title=info.title,
                    doc_type=info.doc_type,
                    date=info.date,
                    page=page_number,
                )
            )
    return chunks


def load_chunks_from_documents(
    docs_folder: Path, chunk_size_words: int, chunk_overlap_words: int
) -> list[Chunk]:
    """Charge tous les PDF du dossier et retourne les chunks de l'ensemble du corpus."""
    if not docs_folder.exists():
        raise FileNotFoundError(f"Dossier de documents introuvable : {docs_folder}")
    pdf_files = sorted(docs_folder.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"Aucun fichier PDF dans {docs_folder}")

    all_chunks: list[Chunk] = []
    for pdf_path in pdf_files:
        try:
            pdf_chunks = chunks_for_pdf(pdf_path, chunk_size_words, chunk_overlap_words)
        except Exception:
            logger.exception("Échec de l'extraction de %s", pdf_path.name)
            continue
        logger.info("%s : %d chunks", pdf_path.name, len(pdf_chunks))
        all_chunks.extend(pdf_chunks)

    if not all_chunks:
        raise ValueError("Aucun texte exploitable n'a été extrait des PDF fournis.")
    return all_chunks


def documents_fingerprint(docs_folder: Path) -> str | None:
    """Empreinte du corpus (noms, tailles, dates de modification) pour détecter un index périmé."""
    if not docs_folder.exists():
        return None
    pdf_files = sorted(docs_folder.glob("*.pdf"))
    if not pdf_files:
        return None
    digest = hashlib.sha256()
    for path in pdf_files:
        stat = path.stat()
        digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8"))
    return digest.hexdigest()
