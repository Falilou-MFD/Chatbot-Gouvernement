# 🇸🇳 Assistant documentaire — Gouvernement du Sénégal

API **RAG** (Retrieval-Augmented Generation) et interface **React** pour interroger en langage naturel les documents officiels du Gouvernement sénégalais : communiqués des conseils des ministres et note au public sur le budget 2026.

Les réponses sont **sourcées** (document, page, extrait, score de pertinence) et citent leurs sources `[1]`, `[2]`… L'assistant refuse de répondre lorsque l'information n'est pas dans le corpus.

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Démarrage rapide (local)](#démarrage-rapide-local)
- [Configuration](#configuration)
- [Ingestion et index](#ingestion-et-index)
- [API](#api)
- [Frontend React](#frontend-react)
- [Tests et évaluation](#tests-et-évaluation)
- [Docker](#docker)
- [Structure du projet](#structure-du-projet)
- [Choix techniques RAG](#choix-techniques-rag)
- [Limites connues et pistes](#limites-connues-et-pistes)

---

## Fonctionnalités

- **Backend FastAPI modulaire** (`app/`) : configuration `pydantic-settings`, logging structuré, gestion d'erreurs propre, `X-Request-ID`, CORS configurable.
- **Embeddings à jour** : `gemini-embedding-001` (remplace `text-embedding-004`, retiré par Google le 14 janvier 2026), avec `task_type` distinct pour les documents (`RETRIEVAL_DOCUMENT`) et les requêtes (`RETRIEVAL_QUERY`).
- **Index persistant** : FAISS (cosinus, `IndexFlatIP` sur vecteurs normalisés) + BM25, sauvegardé sur disque avec manifeste (modèle, paramètres de découpage, empreinte du corpus). Reconstruction automatique si le corpus ou la configuration change.
- **Ingestion hors-ligne** : extraction PDF (PyMuPDF), suppression des en-têtes/pieds répétitifs et numéros de page, découpage récursif par mots (~tokens) avec chevauchement, enrichissement des chunks (titre, date, type, page).
- **Retrieval hybride** : dense + BM25 fusionnés par **Reciprocal Rank Fusion**, seuil de pertinence pour refuser les questions hors corpus.
- **Génération ancrée** : `gemini-2.5-flash`, température 0 par défaut, prompt strict avec citations `[n]`, message de refus standardisé.
- **Multi-tour** : historique de conversation en mémoire (TTL, capacité limitée), réécriture heuristique des questions courtes/anaphoriques (« Et pour l'Intérieur ? »).
- **Streaming SSE** : `POST /api/v1/chat/stream` (événements `sources`, `token`, `done`, `error`).
- **Observabilité** : `GET /health` (liveness), `GET /ready` (readiness + statistiques d'index), logs par requête.
- **Frontend React + TypeScript** (Vite) : chat en streaming, rendu Markdown assaini, cartes de sources avec citations, questions suggérées, arrêt de génération, responsive, accessible.
- **Tests** (50 tests pytest) + **harnais d'évaluation** (golden set, Recall@k, MRR).
- **Docker** : image API non-root avec healthcheck, front nginx multi-stage, `docker-compose.yml`.
- **CI GitHub Actions** : tests backend + build frontend.

---

## Architecture

```
┌─────────────────────┐        ┌──────────────────────────────────────────────┐
│  Front React (Vite) │  HTTP  │                 API FastAPI                   │
│  Chat + SSE +       │ ─────► │  POST /api/v1/chat        (réponse complète) │
│  sources citées     │ ◄───── │  POST /api/v1/chat/stream (SSE)              │
└─────────────────────┘        │  GET  /ready /health /api/v1/documents       │
                               └───────────────┬──────────────────────────────┘
                                               │
                    ┌──────────────────────────┼───────────────────────────┐
                    ▼                          ▼                           ▼
         ┌────────────────────┐     ┌─────────────────────┐     ┌──────────────────┐
         │  Index hybride     │     │  Prompt + citations │     │  Conversations   │
         │  FAISS (cosinus)   │     │  Gemini 2.5 Flash   │     │  (mémoire, TTL)  │
         │  + BM25 → RRF      │     │  temperature 0      │     │  multi-tour      │
         │  seuil de pertinence│    └─────────┬───────────┘     └──────────────────┘
         └─────────┬──────────┘               │
                   │ embeddings               │ API Google Gemini
                   ▼                          ▼
         ┌──────────────────────────────────────────────┐
         │  Corpus PDF (Donnees/) → ingestion → chunks  │
         │  Titre · date · type · page · texte enrichi  │
         └──────────────────────────────────────────────┘
```

---

## Démarrage rapide (local)

### Prérequis

- **Python 3.12** (testé ; 3.13 compatible)
- **Node.js 20+** (testé avec Node 24) et npm
- Une **clé API Google AI Studio** : <https://aistudio.google.com/apikey>

### 1. Backend

```powershell
cd Gouvernement-Senegal

# Environnement virtuel
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS : source .venv/bin/activate

# Dépendances
pip install -r requirements-dev.txt

# Configuration
Copy-Item .env.example .env          # Linux/macOS : cp .env.example .env
# → renseigner GOOGLE_API_KEY dans .env

# (Recommandé) Construire l'index hors-ligne
python scripts/ingest.py

# Lancer l'API
uvicorn main:app --reload --port 8000
```

- Swagger UI : <http://localhost:8000/docs>
- Readiness : <http://localhost:8000/ready>

> Sans index préalable et avec `AUTO_BUILD_INDEX=true`, l'index est construit automatiquement au démarrage (quelques dizaines de secondes selon le quota API). En cas d'échec (clé absente, quota…), l'API reste démarrée mais `/ready` renvoie `503` et `/chat` également, avec un message explicite.

### 2. Frontend

```powershell
cd Gouvernement-Senegal/frontend
npm install
npm run dev
```

Ouvrir <http://localhost:5173>. Le serveur Vite proxifie `/api`, `/health` et `/ready` vers `http://localhost:8000` (configurable via `VITE_PROXY_TARGET`).

---

## Configuration

Toutes les variables se règlent dans `.env` (voir `.env.example`) ou dans l'environnement.

| Variable | Défaut | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | **Obligatoire.** Clé API Google AI Studio |
| `LLM_MODEL` | `gemini-2.5-flash` | Modèle de génération |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Modèle d'embeddings |
| `EMBEDDING_OUTPUT_DIMENSIONALITY` | *(vide)* | Réduction optionnelle (768, 1536, 3072) |
| `TEMPERATURE` | `0.0` | Température du LLM (0 = déterministe) |
| `DOCS_FOLDER` | `Donnees` | Dossier des PDF (relatif à `Gouvernement-Senegal/`) |
| `INDEX_DIR` | `data/index` | Dossier de l'index persisté |
| `AUTO_BUILD_INDEX` | `true` | Construit l'index au démarrage s'il est absent/obsolète |
| `EMBEDDING_BATCH_SIZE` | `16` | Chunks encodés par appel d'embeddings |
| `EMBEDDING_MAX_RETRIES` | `5` | Tentatives en cas de quota/débit dépassé (HTTP 429) |
| `EMBEDDING_RETRY_BASE_DELAY_SECONDS` | `5.0` | Délai de base du backoff exponentiel (le `retryDelay` renvoyé par l'API est respecté) |
| `CHUNK_SIZE_WORDS` | `300` | Taille des chunks en mots (~400 tokens) |
| `CHUNK_OVERLAP_WORDS` | `45` | Chevauchement en mots |
| `TOP_K_DENSE` | `8` | Candidats recherche vectorielle |
| `TOP_K_BM25` | `8` | Candidats recherche lexicale |
| `TOP_K_FINAL` | `5` | Chunks retenus après fusion RRF |
| `MIN_RELEVANCE_SCORE` | `0.74` | Seuil de similarité cosinus (hors corpus → refus sans appel LLM), calibré pour `gemini-embedding-001` |
| `MAX_QUERY_LENGTH` | `1000` | Longueur max d'une question |
| `MAX_HISTORY_TURNS` | `6` | Tours conservés dans l'historique |
| `MAX_CONVERSATIONS` | `500` | Conversations en mémoire |
| `CONVERSATION_TTL_SECONDS` | `3600` | Expiration des conversations |
| `CORS_ORIGINS` | localhost:5173/3000 | Origines autorisées (séparées par des virgules) |
| `LOG_LEVEL` | `INFO` | Niveau de logs |

> **Sécurité** : `.env` est ignoré par Git et par Docker. Ne committez jamais votre clé. Si une clé a été exposée, révoquez-la et régénérez-en une nouvelle.

---

## Ingestion et index

Le corpus est constitué des PDF placés dans `Donnees/` (nommage attendu : `conseil-des-ministres-<jour>-<mois>-<année>.pdf`, `Budget_<année>.pdf` — les autres noms restent supportés avec un type `document`).

```powershell
# Construire l'index (réutilise un index valide s'il existe)
python scripts/ingest.py

# Forcer la reconstruction complète (après modification du corpus ou du modèle)
python scripts/ingest.py --force

# Poser une question en ligne de commande
python scripts/ask.py "Quel est le budget 2026 du ministère de la Justice ?"
python scripts/ask.py --stream "Quelles sont les décisions du Conseil des ministres du 7 janvier 2026 ?"
```

**Fonctionnement de l'ingestion :**
1. Extraction du texte page par page avec PyMuPDF.
2. Détection des lignes répétées sur ≥ 50 % des pages (en-têtes/pieds) et suppression, ainsi que des numéros de page isolés.
3. Découpage récursif en chunks de `CHUNK_SIZE_WORDS` mots (séparateurs paragraphe/phrase/mot).
4. Enrichissement de chaque chunk : `"{Titre} — page {n}\n{contenu}"` pour les embeddings, métadonnées `title`, `doc_type`, `date`, `page`, `source`.
5. Indexation FAISS (cosinus) + BM25, sauvegarde dans `INDEX_DIR` (`faiss.index`, `chunks.json`, `manifest.json`).

L'index est automatiquement invalidé et reconstruit si le modèle d'embeddings, la dimension, les paramètres de découpage ou l'empreinte des PDF ont changé.

> **Quota API gratuit** : l'encodage se fait par lots (`EMBEDDING_BATCH_SIZE`) avec rétry automatique et backoff si le quota par minute est dépassé (HTTP 429) — la construction complète du corpus (~119 chunks) peut prendre 1 à 2 minutes au premier lancement sur le free tier. L'index étant persisté, les démarrages suivants sont immédiats.

---

## API

Base : `http://localhost:8000` — documentation interactive : `/docs`, schéma : `/openapi.json`.

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/` | Statut simple (compatibilité) |
| `GET` | `/health` | Liveness : `{status, version, model}` |
| `GET` | `/ready` | Readiness : `200` si index chargé, `503` sinon (`ready`, `documents`, `chunks`, `embedding_model`, `llm_model`, `error`) |
| `GET` | `/api/v1/documents` | Liste des documents indexés (titre, type, date, pages, chunks) |
| `POST` | `/api/v1/chat` | Réponse complète sourcée |
| `POST` | `/api/v1/chat/stream` | Réponse en streaming (SSE) |

### `POST /api/v1/chat`

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Quel est le budget 2026 du ministère de la Justice ?"}'
```

```json
{
  "answer": "Le budget 2026 du ministère de la Justice est arrêté à 81 354 555 099 FCFA en autorisations d'engagement et à 81 006 199 801 FCFA en crédits de paiement [1].",
  "sources": [
    {
      "index": 1,
      "title": "Budget 2026",
      "document": "Budget_2026.pdf",
      "page": 5,
      "snippet": "BUDGETS DES DIFFÉRENTS DÉPARTEMENTS MINISTÉRIELS MINISTÈRE DE LA JUSTICE Le budget 2026…",
      "score": 0.7123
    }
  ],
  "conversation_id": "2f0c1c1e-…",
  "model": "gemini-2.5-flash",
  "latency_ms": 1870
}
```

- Requête : `{"query": "…", "conversation_id": "…|null"}` (`query` : 1 à `MAX_QUERY_LENGTH` caractères après trim).
- `conversation_id` omis → un nouvel identifiant est créé et renvoyé ; le réutiliser permet le multi-tour.
- Codes d'erreur : `422` validation, `502` échec de génération, `503` service non prêt.
- `sources` ne contient **jamais** de chemin serveur (nom de fichier uniquement).
- Question hors corpus : `200` avec `sources: []` et message de refus, sans appel au LLM.

### `POST /api/v1/chat/stream`

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{"query": "Quelle part du budget 2026 est consacrée à l'\''intégration africaine ?"}'
```

Événements SSE :

```
event: sources
data: {"sources":[{"index":1,"title":"Budget 2026","document":"Budget_2026.pdf","page":10,"snippet":"…","score":0.69}],"conversation_id":"…"}

event: token
data: {"text":"Pas moins de "}

event: token
data: {"text":"18% des crédits…[1]"}

event: done
data: {"answer":"…","sources":[…],"conversation_id":"…","model":"gemini-2.5-flash","latency_ms":1640}
```

En cas d'erreur pendant le stream : `event: error` avec `{"detail": "…"}`.

---

## Frontend React

```powershell
cd frontend
npm install
npm run dev        # http://localhost:5173
npm run build      # vérification TypeScript + build de production dans dist/
```

- **Stack** : React 19, TypeScript, Vite, `react-markdown` + `remark-gfm` + `rehype-sanitize` (Markdown assaini contre le XSS).
- **Streaming** : lecture du flux SSE via `fetch` + `ReadableStream` (`src/api.ts`), parsing des événements `sources` / `token` / `done` / `error`.
- **Fonctionnalités** : fil de conversation, bulles utilisateur/assistant, indicateur de saisie, rendu Markdown, cartes de sources (mises en évidence si citées), questions suggérées, bouton Arrêter (`AbortController`), bouton « Nouvelle conversation », persistance du `conversation_id` en `localStorage`, badge d'état du service (`/ready`), bannière d'alerte, responsive et accessible (`aria-live`, focus visibles, `prefers-reduced-motion`).
- **Configuration** : `VITE_API_BASE_URL` (vide = même origine : proxy Vite en dev, nginx en production Docker). Voir `frontend/.env.example`.
- **Production** : `frontend/Dockerfile` (build Node puis nginx) ; `nginx.conf` sert la SPA, met en cache les assets et **proxifie `/api`, `/health`, `/ready` vers `api:8000` sans buffering** (indispensable pour le SSE).

---

## Tests et évaluation

```powershell
# Tests backend (embeddings et LLM factices : aucun appel API, aucune clé nécessaire)
.\.venv\Scripts\python.exe -m pytest

# Évaluation du retrieval sur le golden set (nécessite un index construit + clé API)
python scripts/evaluate.py
python scripts/evaluate.py --show-failures --json-out eval/results.json
```

**Couverture des tests (50) :** métadonnées, nettoyage/ingestion (PDF synthétiques), chunking, RRF, réécriture de requête, construction/recherche/sauvegarde/chargement de l'index, invalidation du manifeste, seuil hors corpus, prompt/citations, conversations, métriques, et API complète (`/health`, `/ready`, `/documents`, `/chat`, `/chat/stream`, validation, CORS, erreurs 502/503, SSE erreur).

**Évaluation** : `eval/golden_set.json` contient 14 questions de référence (conseils des ministres + budget) avec document attendu et mots-clés de preuve, plus 3 questions hors domaine. Métriques calculées : **Recall@1/3/5** et **MRR**. Le score cosinus du meilleur résultat dense sert de garde-fou hors corpus (`MIN_RELEVANCE_SCORE`) : ajustez-le à l'aide du harnais.

---

## Docker

```powershell
# 1. Renseigner GOOGLE_API_KEY dans .env
# 2. Lancer l'ensemble (API + frontend)
docker compose up --build
```

- API : <http://localhost:8000> (Swagger `/docs`)
- Frontend : <http://localhost:3000>
- L'index est persisté dans le volume nommé `rag_index` (`/app/data`), le frontend est servi par nginx sur le port 80 du conteneur et proxifie l'API (même origine → pas de CORS).
- L'image API tourne avec un utilisateur non-root, un `HEALTHCHECK` et des dépendances épinglées. Le build frontend est multi-stage (Node → nginx).
- Après modification du corpus local : `docker compose exec api python scripts/ingest.py --force` (ou supprimer le volume).

---

## Structure du projet

```
Chatbot-Gouvernement/
├── .github/workflows/ci.yml        # CI : pytest + build frontend
├── .gitattributes
├── .gitignore
└── Gouvernement-Senegal/
    ├── app/
    │   ├── main.py                 # create_app, lifespan, middlewares, routeurs
    │   ├── core/
    │   │   ├── config.py           # Settings (pydantic-settings)
    │   │   └── logging.py
    │   ├── schemas/chat.py         # ChatRequest, ChatResponse, Source, …
    │   ├── api/
    │   │   ├── deps.py
    │   │   └── routes/{chat,health,documents}.py
    │   └── services/
    │       ├── metadata.py         # titre/date/type depuis le nom de fichier
    │       ├── ingestion.py        # PDF → nettoyage → chunks
    │       ├── retrieval.py        # FAISS + BM25 + RRF + persistance
    │       ├── generation.py       # prompt, LLM, sources, citations
    │       ├── conversations.py    # historique multi-tour (mémoire, TTL)
    │       ├── rag.py              # orchestration (answer / stream)
    │       └── evaluation.py       # Recall@k, MRR
    ├── scripts/
    │   ├── ingest.py               # construction hors-ligne de l'index
    │   ├── ask.py                  # CLI question/réponse
    │   └── evaluate.py             # harnais d'évaluation du retrieval
    ├── eval/golden_set.json        # questions de référence
    ├── tests/                      # 50 tests pytest
    ├── frontend/                   # React 19 + TypeScript + Vite
    │   ├── src/{App.tsx,api.ts,types.ts,styles.css}
    │   ├── src/components/{Header,MessageList,MessageBubble,Composer,Markdown}.tsx
    │   ├── src/utils/citations.ts
    │   ├── Dockerfile + nginx.conf
    │   └── package.json
    ├── Donnees/                    # corpus PDF (9 documents, 95 pages)
    ├── Captures/                   # captures d'écran historiques
    ├── main.py                     # point d'entrée uvicorn (from app.main import app)
    ├── Dockerfile
    ├── docker-compose.yml
    ├── requirements.txt            # versions épinglées
    ├── requirements-dev.txt
    ├── pytest.ini
    ├── .env.example
    └── README.md
```

---

## Choix techniques RAG

| Étape | Choix | Justification |
|---|---|---|
| Extraction | PyMuPDF, nettoyage en-têtes/pieds par fréquence | Texte propre sans boilerplate répétitif, sans dépendance lourde |
| Découpage | Récursif par mots (300 / 45), enrichi du titre | ~400 tokens (limite d'embedding 2048 tokens), contexte document retrouvé même si le chunk est isolé |
| Embeddings | `gemini-embedding-001`, `task_type` document/requête | Modèle supporté en 2026, asymétrie requête/document |
| Recherche dense | FAISS `IndexFlatIP` sur vecteurs normalisés | Cosinus exact, pas de dépendance à `langchain-community` (déprécié), persistance sans pickle |
| Recherche lexicale | BM25 (stopwords français retirés) | Noms propres, montants exacts, sigles (JOJ, SND, FCFA) |
| Fusion | RRF (k=60, poids dense 1.0 / BM25 0.5) | Robuste aux échelles de scores différentes, sans réglage fin |
| Garde-fou | Seuil cosinus `MIN_RELEVANCE_SCORE` | Refus des questions hors corpus sans appel LLM |
| Génération | `gemini-2.5-flash`, température 0, citations `[n]` | Réponses ancrées, déterministes, vérifiables |
| Multi-tour | Historique en mémoire + réécriture heuristique des questions courtes | Simple et sans coût LLM supplémentaire |

> Note : `langchain-community` et `pypdf` ont été retirés des dépendances (le premier est en fin de vie, le second était inutilisé). `RAG.py` (script brouillon avec question en dur) a été remplacé par `scripts/ask.py` et le service `app/services/rag.py`.

---

## Limites connues et pistes

- **Extraction des tableaux** : `Budget_2026.pdf` contient de nombreux tableaux ; l'extraction linéaire PyMuPDF préserve le texte mais pas la structure des colonnes. Pour des questions chiffrées avancées, envisager une extraction *layout-aware* (Docling/Marker) ou l'envoi des pages en image à un modèle multimodal.
- **Historique en mémoire** : non partagé entre workers/redémarrages ; pour la production multi-instances, utiliser Redis (ou une base) et un rate-limiting/authentification par API key ou reverse proxy.
- **Reranker** : non inclus pour limiter les dépendances ; un cross-encoder multilingue (top-20 → top-5) est la prochaine amélioration à mesurer via le harnais d'évaluation.
- **Évaluation de la génération** : le harnais évalue le retrieval ; ajouter un LLM-as-judge (faithfulness/correctness) et un jeu de réponses de référence pour compléter.
- **PDF scannés / OCR** : les PDF sans couche texte ne sont pas gérés ; prévoir un OCR (Tesseract) si le corpus s'élargit.
