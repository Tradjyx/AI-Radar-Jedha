import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, StringConstraints

from core.db import get_connection
from core.llm import LLMError
from core.profile import get_votes, record_chat, record_click, record_vote, refresh_profile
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
    -- articles gardés après nettoyage (pas les bruts écartés, ex. papiers HF sous 50 votes)
    (SELECT count(*) FROM articles a JOIN raw_articles r ON r.id = a.raw_id
      WHERE r.fetched_at >= %(week)s)                                     AS collected_week,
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


# GET /stats : les chiffres du bandeau (total, ajoutés en 7 jours, sources, dernière collecte)
@app.get("/stats")
def stats():
    week = datetime.now(timezone.utc) - timedelta(days=7)
    with get_connection() as conn:
        return conn.execute(STATS_SQL, {"week": week}).fetchone()


# POST /chat : réponse du radar à une question, avec ses sources (rag/answer.py)
# Corps : {"question": "..."} ; espaces retirés, puis 1 à 500 caractères (sinon 422)
class ChatRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    user_id: int | None = None  # facultatif : la question devient un signal du profil


@app.post("/chat")
def chat(body: ChatRequest):
    if not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(503, "Le chat n'est pas configuré : la clé OPENROUTER_API_KEY "
                                 "manque dans le .env de l'API.")
    try:
        reply = answer(body.question)
    except (LLMError, requests.RequestException) as err:  # service saturé, clé refusée, crédit épuisé
        raise HTTPException(502, "Le service de réponse (OpenRouter) a échoué : service saturé, "
                                 "clé refusée ou crédit épuisé. Réessayez plus tard.") from err
    if body.user_id is not None and reply["sources"]:
        remember_question(body.user_id, body.question)
    return reply


def remember_question(user_id, question):
    """La question devient un signal du profil (core/profile.py), seulement si le radar a trouvé
    des articles : une question hors sujet ne déplace pas le profil. Un échec ici ne doit pas
    empêcher la réponse d'arriver : on le note dans le terminal et on continue."""
    from rag.retrieval import get_model  # déjà chargé par la recherche : encoder est immédiat
    try:
        vector = get_model().encode(question)
        with get_connection() as conn:
            if conn.execute("SELECT 1 FROM users WHERE id = %s", (user_id,)).fetchone():
                record_chat(conn, user_id, question, vector)
                refresh_profile(conn, user_id)
    except Exception as err:  # noqa: BLE001
        print(f"[profil] question non enregistrée pour l'utilisateur {user_id} : {err}")


# --- Profil qui s'améliore à l'usage (core/profile.py) ---
# Attention : pas encore d'authentification sur l'API, l'user_id est passé tel quel.

FOR_YOU_SQL = """
SELECT a.id, a.title, a.abstract, a.summary, a.theme, a.url, a.published_at,
       a.primary_category, r.source,
       1 - (a.embedding <=> CAST(%(profile)s AS vector)) AS score
FROM articles a
JOIN raw_articles r ON r.id = a.raw_id
WHERE a.embedding IS NOT NULL
  AND (a.published_at >= %(since)s OR %(since)s IS NULL)
  -- même règle que le fil général (/articles) : arXiv seulement sur les 3 derniers jours
  AND (r.source <> 'arxiv' OR a.published_at >= NOW() - INTERVAL '3 days')
  AND NOT EXISTS (SELECT 1 FROM user_signals s          -- les articles 👎 sortent du fil
                  WHERE s.user_id = %(user_id)s AND s.article_id = a.id AND s.kind = 'dislike')
ORDER BY a.embedding <=> CAST(%(profile)s AS vector)
"""


def check_user(conn, user_id):
    if conn.execute("SELECT 1 FROM users WHERE id = %s", (user_id,)).fetchone() is None:
        raise HTTPException(404, "Utilisateur inconnu")


# GET /users/3/feed?days=7 : le fil « Pour vous », trié du plus proche au plus loin du profil.
# score = similarité cosinus entre l'article et le profil (1 = identique).
@app.get("/users/{user_id}/feed")
def for_you(user_id: int, days: int | None = Query(None, ge=1)):
    since = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    with get_connection() as conn:
        check_user(conn, user_id)
        profile = conn.execute("SELECT profile_embedding::text AS p FROM users WHERE id = %s",
                               (user_id,)).fetchone()["p"]
        if profile is None:  # compte créé avant cette fonctionnalité : on le calcule maintenant
            vector = refresh_profile(conn, user_id)
            profile = None if vector is None else str(vector.tolist())
        if profile is None:  # ni intérêts ni signaux : fil chronologique
            rows = conn.execute(ARTICLES_SQL, {"since": since}).fetchall()
            return [{**row, "score": None} for row in rows]
        return conn.execute(FOR_YOU_SQL, {"profile": profile, "since": since,
                                          "user_id": user_id}).fetchall()


# GET /users/3/votes : {article_id: "like" | "dislike"}, pour l'état des boutons 👍 / 👎
@app.get("/users/{user_id}/votes")
def votes(user_id: int):
    with get_connection() as conn:
        return get_votes(conn, user_id)


class Vote(BaseModel):
    article_id: int
    vote: Literal["like", "dislike"]


# POST /users/3/votes  {"article_id": 42, "vote": "like"} : 👍 / 👎 (recliquer annule)
@app.post("/users/{user_id}/votes")
def vote(user_id: int, body: Vote):
    with get_connection() as conn:
        check_user(conn, user_id)
        if conn.execute("SELECT 1 FROM articles WHERE id = %s", (body.article_id,)).fetchone() is None:
            raise HTTPException(404, "Article inconnu")
        current = record_vote(conn, user_id, body.article_id, body.vote)
        refresh_profile(conn, user_id)
    return {"article_id": body.article_id, "vote": current}


# GET /go/42?user_id=3 : lien des cartes. Note le clic, puis redirige vers la source.
# On ne redirige que vers l'URL enregistrée en base, jamais vers une adresse passée en paramètre.
@app.get("/go/{article_id}")
def go(article_id: int, user_id: int | None = None):
    with get_connection() as conn:
        row = conn.execute("SELECT url FROM articles WHERE id = %s", (article_id,)).fetchone()
        if row is None or not row["url"]:
            raise HTTPException(404, "Article inconnu")
        if user_id is not None and conn.execute(
                "SELECT 1 FROM users WHERE id = %s", (user_id,)).fetchone():
            record_click(conn, user_id, article_id)
            refresh_profile(conn, user_id)
    return RedirectResponse(row["url"], status_code=307)
