"""Collecte des papiers arXiv récents et envoi dans la table raw_articles (Neon).

Exemples :
    python -m ingestion.arxiv --dry-run              # affiche sans rien écrire en base
    python -m ingestion.arxiv                        # 3 derniers jours, cs.AI + cs.CL
    python -m ingestion.arxiv --days 3 --categories cs.AI cs.CL cs.LG

Règles d'usage de l'API arXiv : 1 requête toutes les 3 s maximum, pages de 100 résultats.
Les papiers déjà en base (même id arXiv) sont ignorés : on peut relancer sans créer de doublons.
"""
import argparse
import re
import time
from datetime import datetime, timedelta, timezone

import feedparser
import requests

API_URL = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "ai-radar-student-project"}
PAGE_SIZE = 100
PAUSE = 3  # secondes entre deux requêtes
DEFAULT_CATEGORIES = ["cs.AI", "cs.CL"]


def build_query(categories, since, until):
    cats = " OR ".join(f"cat:{c}" for c in categories)
    fmt = "%Y%m%d%H%M"
    return f"({cats}) AND submittedDate:[{since.strftime(fmt)} TO {until.strftime(fmt)}]"


def parse_entry(e):
    """Transforme une entrée arXiv en payload brut pour raw_articles.
    Le texte est gardé tel quel : le nettoyage se fait dans processing/clean.py."""
    # "http://arxiv.org/abs/2611.31240v1" -> "2611.31240" (sans numéro de version)
    arxiv_id = re.sub(r"v\d+$", "", e.id.rsplit("/abs/", 1)[-1])
    return {
        "external_id": arxiv_id,
        "title": e.title,
        "url": f"https://arxiv.org/abs/{arxiv_id}",
        "published_at": e.published,
        "content": e.summary,
        "version": e.id.rsplit("/abs/", 1)[-1],
        "authors": [a.name for a in e.get("authors", [])],
        "categories": [t.term for t in e.get("tags", [])],
        "primary_category": e.get("arxiv_primary_category", {}).get("term"),
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        "comment": e.get("arxiv_comment"),
    }


def fetch_arxiv(categories=DEFAULT_CATEGORIES, days=1, max_results=1000):
    """Récupère les papiers soumis ces `days` derniers jours, page par page."""
    until = datetime.now(timezone.utc)
    since = until - timedelta(days=days)
    query = build_query(categories, since, until)
    items, start, total = [], 0, None
    while start < max_results:
        params = {"search_query": query, "sortBy": "submittedDate", "sortOrder": "descending",
                  "start": start, "max_results": min(PAGE_SIZE, max_results - start)}
        resp = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
        resp.raise_for_status()
        feed = feedparser.parse(resp.text)
        total = int(feed.feed.get("opensearch_totalresults", 0))
        if not feed.entries:
            break
        items.extend(parse_entry(e) for e in feed.entries)
        print(f"  page {start // PAGE_SIZE + 1} : {len(items)}/{min(total, max_results)} papiers")
        start += len(feed.entries)
        if start >= total:
            break
        time.sleep(PAUSE)
    return items


def main():
    parser = argparse.ArgumentParser(description="Collecte arXiv -> Neon")
    # 3 jours par défaut : l'index de l'API a du retard (quelques heures, plus le week-end),
    # une fenêtre de 24 h ferait rater des papiers. Les doublons sont ignorés à l'insertion.
    parser.add_argument("--days", type=float, default=3, help="fenêtre en jours (défaut : 3)")
    parser.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    parser.add_argument("--max", type=int, default=1000, help="nombre maximum de papiers")
    parser.add_argument("--dry-run", action="store_true", help="affiche sans écrire en base")
    args = parser.parse_args()

    print(f"arXiv {' + '.join(args.categories)}, {args.days} jour(s) :")
    items = fetch_arxiv(args.categories, args.days, args.max)
    print(f"{len(items)} papiers récupérés")

    if args.dry_run:
        for it in items[:5]:
            print(f"- {it['published_at'][:16]} | {it['primary_category']} | {' '.join(it['title'].split())[:80]}")
        return

    from core.db import insert_raw_articles  # importé ici : --dry-run marche sans base
    inserted = insert_raw_articles("arxiv", items)
    print(f"{inserted} nouveaux articles bruts en base, {len(items) - inserted} déjà présents")
    print("Étape suivante : python -m processing.clean")


if __name__ == "__main__":
    main()
