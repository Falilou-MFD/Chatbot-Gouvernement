"""Extraction des métadonnées d'un document à partir de son nom de fichier."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MONTH_NUMBERS = {
    "janvier": 1,
    "fevrier": 2,
    "février": 2,
    "mars": 3,
    "avril": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "aout": 8,
    "août": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
    "décembre": 12,
}

MONTH_LABELS = {
    1: "janvier",
    2: "février",
    3: "mars",
    4: "avril",
    5: "mai",
    6: "juin",
    7: "juillet",
    8: "août",
    9: "septembre",
    10: "octobre",
    11: "novembre",
    12: "décembre",
}

_CONSEL_RE = re.compile(r"conseil-des-ministres-(\d{1,2})-([a-zéèêàâîôûç]+)-(\d{4})")
_YEAR_RE = re.compile(r"(20\d{2})")


@dataclass(frozen=True)
class DocumentInfo:
    title: str
    doc_type: str
    date: str | None = None


def parse_document_info(filename: str) -> DocumentInfo:
    """Déduit titre, type et date d'un fichier du corpus (ex. conseil-des-ministres-7-janvier-2026.pdf)."""
    stem = Path(filename).stem
    normalized = stem.lower().replace("_", "-")

    match = _CONSEL_RE.search(normalized)
    if match:
        day = int(match.group(1))
        month = MONTH_NUMBERS.get(match.group(2))
        year = int(match.group(3))
        if month and 1 <= day <= 31:
            title = f"Conseil des ministres du {day} {MONTH_LABELS[month]} {year}"
            return DocumentInfo(
                title=title,
                doc_type="conseil_des_ministres",
                date=f"{year:04d}-{month:02d}-{day:02d}",
            )

    if "budget" in normalized:
        year_match = _YEAR_RE.search(normalized)
        if year_match:
            year = year_match.group(1)
            return DocumentInfo(title=f"Budget {year}", doc_type="budget", date=None)
        return DocumentInfo(title="Budget", doc_type="budget", date=None)

    human_title = re.sub(r"[-_]+", " ", stem).strip() or stem
    return DocumentInfo(title=human_title, doc_type="document", date=None)
