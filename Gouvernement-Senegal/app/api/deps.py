"""Dépendances FastAPI partagées."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_rag(request: Request):
    return request.app.state.rag
