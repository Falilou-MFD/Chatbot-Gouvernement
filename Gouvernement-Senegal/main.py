"""Point d'entrée de l'API.

Lancement local :  uvicorn main:app --reload
Lancement Docker : uvicorn main:app --host 0.0.0.0 --port 8000
"""

from app.main import app

__all__ = ["app"]
