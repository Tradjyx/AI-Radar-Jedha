from fastapi import FastAPI, Query

from core.db import get_connection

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