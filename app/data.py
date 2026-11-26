"""Lecture des données pour l'interface (lecture seule : aucune écriture dans Neon)."""
from datetime import datetime, timedelta, timezone

import pandas as pd

from core.db import get_connection

ARTICLES_SQL = """
SELECT a.id, a.title, a.abstract, a.summary, a.theme, a.url, a.published_at,
       a.primary_category, r.source
FROM articles a
JOIN raw_articles r ON r.id = a.raw_id
WHERE a.published_at >= %(since)s OR %(since)s IS NULL
ORDER BY a.published_at DESC NULLS LAST, a.id DESC
"""

STATS_SQL = """
SELECT
    (SELECT count(*) FROM articles)                                         AS total,
    (SELECT count(*) FROM raw_articles WHERE fetched_at >= %(week)s)        AS collected_week,
    (SELECT count(DISTINCT source) FROM raw_articles)                       AS sources,
    (SELECT max(fetched_at) FROM raw_articles)                              AS last_fetch
"""


def load_articles(days=None):
    """Articles nettoyés, du plus récent au plus ancien. days=None : tout."""
    since = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    with get_connection() as conn:
        rows = conn.execute(ARTICLES_SQL, {"since": since}).fetchall()
    return pd.DataFrame(rows, columns=["id", "title", "abstract", "summary", "theme", "url",
                                       "published_at", "primary_category", "source"])


def load_stats():
    week = datetime.now(timezone.utc) - timedelta(days=7)
    with get_connection() as conn:
        return conn.execute(STATS_SQL, {"week": week}).fetchone()


def filter_articles(df, theme=None, query=""):
    """Filtre par thème et par mots (tous les mots doivent apparaître dans titre ou résumé)."""
    if theme:
        df = df[df["theme"] == theme]
    words = query.lower().split()
    if words:
        text = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.lower()
        mask = pd.Series(True, index=df.index)
        for w in words:
            mask &= text.str.contains(w, regex=False)
        df = df[mask]
    return df
