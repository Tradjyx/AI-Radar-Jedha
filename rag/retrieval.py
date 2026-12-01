
from functools import lru_cache

from processing.embed import load_model
from core.db import get_connection


@lru_cache(maxsize=1)
def get_model():
    """Charge le modèle d'Adam une seule fois."""
    return load_model()


def retrieve_articles(question, limit=20, min_similarity=0.5, days=None, min_days=None,
                      max_id=None, now=None):
    """Récupère les articles pertinents avec un filtre temporel facultatif.

    days     : articles publiés il y a au plus `days` jours (None = pas de limite)
    min_days : articles publiés il y a au moins `min_days` jours (None = pas de limite)
    Exemple : days=14, min_days=7 -> les articles de la semaine dernière.
    max_id   : articles d'id inférieur ou égal (None = tous) ; sert à l'évaluation (eval/).
    now      : date à partir de laquelle on compte les jours (None = maintenant) ; idem."""

    question = question.strip()

    if not question:
        return []

    # Vectoriser la question
    model = get_model()
    vector = model.encode(question)
    embedding = str(vector.tolist())

    # Recherche vectorielle dans Neon
    sql = """
        SELECT id, title, abstract, summary, url, published_at,
               1 - (embedding <=> CAST(%(embedding)s AS vector))
               AS similarity
        FROM articles
        WHERE embedding IS NOT NULL
        AND (
            CAST(%(days)s AS integer) IS NULL
            OR published_at >= COALESCE(CAST(%(now)s AS timestamptz), NOW()) - CAST(%(days)s AS integer) * INTERVAL '1 day'
        )
        AND (
            CAST(%(min_days)s AS integer) IS NULL
            OR published_at <= COALESCE(CAST(%(now)s AS timestamptz), NOW()) - CAST(%(min_days)s AS integer) * INTERVAL '1 day'
        )
        AND (CAST(%(max_id)s AS integer) IS NULL OR id <= CAST(%(max_id)s AS integer))
        ORDER BY embedding <=> CAST(%(embedding)s AS vector)
        LIMIT %(limit)s
    """

    with get_connection() as conn:
        articles = conn.execute(
            sql,
            {
                "embedding": embedding,
                "limit": limit,
                "days": days,
                "min_days": min_days,
                "max_id": max_id,
                "now": now
            }
        ).fetchall()

    # Garder uniquement les articles suffisamment pertinents
    return [
        article for article in articles
        if article["similarity"] >= min_similarity
    ]


if __name__ == "__main__":
    question = input("Pose ta question : ")

    articles = retrieve_articles(question)

    print(f"\n{len(articles)} articles pertinents trouvés")

    for article in articles:
        print("\nTitre :", article["title"])
        print("Date :", article["published_at"])
        print("Similarité :", article["similarity"])
        print("URL :", article["url"])

    if not articles:
        print("Aucun article suffisamment pertinent.")

