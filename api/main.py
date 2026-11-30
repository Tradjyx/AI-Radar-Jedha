import os
from datetime import datetime, timedelta, timezone
from typing import Annotated

import requests
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, StringConstraints

from core.db import get_connection
from core.llm import LLMError
from rag.answer import answer

# On crée l'application : c'est le "serveur"
app = FastAPI(title="AI Radar API")


@app.get("/health")
def health():
    return {"status": "ok"}


# GET /feed : les derniers articles, du plus récent au plus ancien
# Options dans l'adresse : /feed?limit=10&theme=NLP
@app.get("/feed")
def feed(
    limit: int = Query(20, ge=1, le=100),   # combien d'articles (20 par défaut, 100 max)
    theme: str | None = None,               # filtrer sur un thème (facultatif)
):
    sql = """
        SELECT id, title, abstract, authors, primary_category,
               url, published_at, theme, summary
        FROM articles
    """
    params = {"limit": limit}

    if theme:
        sql += " WHERE theme = %(theme)s"
        params["theme"] = theme

    sql += " ORDER BY published_at DESC NULLS LAST LIMIT %(limit)s"

    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()

    return rows

# --- Routes utilisées par le front Streamlit (app/data.py) ---

ARTICLES_SQL = """
SELECT a.id, a.title, a.abstract, a.summary, a.theme, a.url, a.published_at,
       a.primary_category, r.source
FROM articles a
JOIN raw_articles r ON r.id = a.raw_id
WHERE (a.published_at >= %(since)s OR %(since)s IS NULL)
  -- arXiv : seulement les 3 derniers jours dans le fil (le papier reste en base pour le RAG)
  AND (r.source <> 'arxiv' OR a.published_at >= NOW() - INTERVAL '3 days')
ORDER BY a.published_at DESC NULLS LAST, a.id DESC
"""

STATS_SQL = """
SELECT
    (SELECT count(*) FROM articles)                                         AS total,
    (SELECT count(*) FROM raw_articles WHERE fetched_at >= %(week)s)        AS collected_week,
    (SELECT count(DISTINCT source) FROM raw_articles)                       AS sources,
    (SELECT max(fetched_at) FROM raw_articles)                              AS last_fetch
"""


# GET /articles : les articles nettoyés, avec leur source
# /articles?days=7 : seulement ceux des 7 derniers jours (sans days : tout)
@app.get("/articles")
def articles(days: int | None = Query(None, ge=1)):
    since = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    with get_connection() as conn:
        return conn.execute(ARTICLES_SQL, {"since": since}).fetchall()


# GET /stats : les chiffres du bandeau (total, collectés cette semaine, sources, dernière collecte)
@app.get("/stats")
def stats():
    week = datetime.now(timezone.utc) - timedelta(days=7)
    with get_connection() as conn:
        return conn.execute(STATS_SQL, {"week": week}).fetchone()


# POST /chat : réponse du radar à une question, avec ses sources (rag/answer.py)
# Corps : {"question": "..."} ; espaces retirés, puis 1 à 500 caractères (sinon 422)
class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


@app.post("/chat")
def chat(body: ChatRequest):
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(503, "Le chat n'est pas configuré : la clé OPENROUTER_API_KEY "
                                 "manque dans le .env de l'API.")
    try:
        return answer(body.question)
    except (LLMError, requests.RequestException) as err:  # service saturé, clé refusée, crédit épuisé
        raise HTTPException(502, "Le service de réponse (OpenRouter) a échoué : service saturé, "
                                 "clé refusée ou crédit épuisé. Réessayez plus tard.") from err
