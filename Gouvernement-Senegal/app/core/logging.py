"""Configuration centralisée des logs."""

from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure le format des logs (sans écraser les handlers existants)."""
    numeric_level = getattr(logging, str(level).upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
