"""Collecte Hugging Face Daily Papers -> raw_articles (Neon).

Chaque jour ouvré, Hugging Face met en avant une sélection de papiers (presque tous sur arXiv)
que la communauté vote. L'API renvoie tous les papiers d'un jour, triés par votes :
    GET https://huggingface.co/api/daily_papers?date=AAAA-MM-JJ
Rien le samedi ni le dimanche : un jour vide est normal.

Pourquoi J-3 : un papier déjà en base n'est jamais relu (insert_raw_articles ignore les
doublons), ses votes restent donc ceux de la première collecte. Lus à J-1, ils sont encore
jeunes (médiane 7) ; à J-3 ils ont mûri, et le seuil de sélection (MIN_UPVOTES dans
processing/clean.py) compare des votes comparables.

Exemples :
    python -m ingestion.huggingface --dry-run              # J-3 : liste triée par votes, n'écrit rien
    python -m ingestion.huggingface                        # collecte J-3 dans raw_articles
    python -m ingestion.huggingface --date 2026-11-24      # un jour précis (rattrapage)
    python -m ingestion.huggingface --since 2026-06-01     # historique : du 1er juin à J-3
    python -m ingestion.huggingface --since 2026-11-20 --until 2026-11-22
"""
import argparse
import sys
import time
from datetime import UTC, date, datetime, timedelta

import requests

SOURCE = "huggingface"
HF_URL = "https://huggingface.co/api/daily_papers"
HEADERS = {"User-Agent": "ai-radar-student-project"}
LAG_DAYS = 3        # jour collecté par défaut : J-3 (votes mûrs, voir plus haut)
# Sans `limit`, l'API s'arrête à 50 papiers (73 le 24/11) ; au-delà de 100, elle répond 400.
# On demande donc des pages de 100 (paramètre `p` = numéro de page, à partir de 0).
# Mêmes constantes que ingestion/fulltext.py (chantier data lake).
HF_PAGE_SIZE = 100
MAX_HF_PAGES = 20   # 2 000 papiers par jour : au-delà, la pagination est suspecte
PAUSE = 1.0         # secondes entre deux appels, par politesse envers l'API
RETRIES = 2         # nouvelles tentatives si l'API répond 429 ou 5xx
RETRY_WAIT = 10     # secondes d'attente, multipliées par le numéro de la tentative
RETRY_STATUS = {429, 500, 502, 503, 504}
WEEKDAYS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]


def default_day(now=None):
    """Jour collecté par défaut : J-3, compté en UTC comme les jours de Hugging Face."""
    now = now or datetime.now(UTC)
    return now.astimezone(UTC).date() - timedelta(days=LAG_DAYS)


def days_between(since, until):
    """Jours de `since` à `until`, bornes comprises."""
    if until < since:
        raise ValueError(f"--until ({until}) est avant --since ({since})")
    return [since + timedelta(days=i) for i in range((until - since).days + 1)]


def to_article(item, hf_date):
    """Transforme un élément de l'API en payload pour raw_articles.

    Respecte le contrat REQUIRED_FIELDS de core/db.py. `hf_date` est le jour demandé à l'API ;
    `raw` garde l'élément tel quel, pour pouvoir en tirer d'autres champs plus tard."""
    paper = item.get("paper") or {}
    paper_id = paper.get("id")  # id arXiv sans version : le même que l'external_id de la source arxiv
    return {
        "external_id": paper_id,
        "title": paper.get("title") or item.get("title"),
        "content": paper.get("summary") or item.get("summary") or "",
        "authors": [author["name"] for author in paper.get("authors") or [] if author.get("name")],
        "categories": None,
        "primary_category": None,
        "url": f"https://huggingface.co/papers/{paper_id}",
        "pdf_url": f"https://arxiv.org/pdf/{paper_id}",
        # jour de mise en avant sur HF ; à défaut, date de publication arXiv
        "published_at": paper.get("submittedOnDailyAt") or paper.get("publishedAt"),
        "arxiv_id": paper_id,
        "upvotes": paper.get("upvotes") or 0,
        "ai_summary": paper.get("ai_summary"),
        "ai_keywords": paper.get("ai_keywords") or [],
        "github_repo": paper.get("githubRepo"),
        "hf_date": hf_date.isoformat(),
        "raw": item,
    }


def fetch_page(day, page, get=None, sleep=time.sleep):
    """Une page de l'API pour un jour. Réessaie sur 429 / 5xx.
    Renvoie None pour une erreur 4xx (hors 429) après la 1re page : c'est la fin de la liste."""
    get = get or requests.get
    params = {"date": day.isoformat(), "limit": HF_PAGE_SIZE, "p": page}
    for attempt in range(RETRIES + 1):
        response = get(HF_URL, params=params, headers=HEADERS, timeout=30)
        if response.status_code in RETRY_STATUS and attempt < RETRIES:
            sleep(RETRY_WAIT * (attempt + 1))
            continue
        if page and 400 <= response.status_code < 500 and response.status_code != 429:
            return None
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            raise TypeError(f"Réponse inattendue de l'API Hugging Face pour le {day} : "
                            f"{type(data).__name__} au lieu d'une liste")
        return data


def fetch_day(day, get=None, sleep=time.sleep):
    """Tous les papiers d'un jour (liste brute de l'API, triée par votes ; vide le week-end).

    Pour qu'une pagination défaillante ne boucle pas, une page sans id nouveau (`p` ignoré)
    ou une erreur 4xx après la 1re page marquent la fin de la liste ; au-delà de
    MAX_HF_PAGES, c'est une erreur."""
    items = {}
    for page in range(MAX_HF_PAGES):
        if page:
            sleep(PAUSE)
        batch = fetch_page(day, page, get, sleep)
        if batch is None:
            break
        ids = {(item.get("paper") or {}).get("id") for item in batch}
        if page and ids <= items.keys():
            break  # page déjà reçue : l'API ignore `p`
        for item in batch:
            # un papier qui change de page entre deux appels ne doit pas compter deux fois
            items.setdefault((item.get("paper") or {}).get("id"), item)
        if len(batch) < HF_PAGE_SIZE:
            break
    else:
        raise RuntimeError(f"Hugging Face {day} : plus de {MAX_HF_PAGES} pages, pagination suspecte")
    return list(items.values())


def iter_days(days, get=None, sleep=time.sleep):
    """Pour chaque jour, dans l'ordre : (jour, payloads). Une pause de PAUSE s entre deux appels."""
    for i, day in enumerate(days):
        if i:
            sleep(PAUSE)
        yield day, [to_article(item, day) for item in fetch_day(day, get, sleep)]


def fetch_huggingface(days=None, get=None, sleep=time.sleep):
    """Payloads des jours demandés (par défaut le seul jour J-3), un appel à l'API par jour."""
    return [a for _, articles in iter_days(days or [default_day()], get, sleep) for a in articles]


def is_suspicious_empty(day, articles):
    """Un jour de semaine sans aucun papier est inhabituel (le week-end, c'est normal)."""
    return not articles and day.weekday() < 5


# --- Script ----------------------------------------------------------------------------------

def day_line(day, articles, threshold, inserted=None):
    selected = sum((a["upvotes"] or 0) >= threshold for a in articles)
    line = f"{day} ({WEEKDAYS[day.weekday()]}) : {len(articles)} papiers, {selected} à {threshold} votes ou plus"
    if inserted is not None:
        line += f", {inserted} nouveaux"
    if is_suspicious_empty(day, articles):
        line += "  ⚠ jour de semaine vide"
    return line


def ranked_lines(articles, threshold):
    """Papiers triés par votes décroissants ; ✓ = au-dessus du seuil de sélection."""
    ranked = sorted(articles, key=lambda a: a["upvotes"] or 0, reverse=True)
    return [f"{a['upvotes']:>5} {'✓' if (a['upvotes'] or 0) >= threshold else ' '} {a['hf_date']}  "
            f"{a['external_id']:<11} {' '.join((a['title'] or '').split())[:90]}"
            for a in ranked]


def main():
    parser = argparse.ArgumentParser(description="Collecte Hugging Face Daily Papers -> raw_articles")
    when = parser.add_mutually_exclusive_group()
    when.add_argument("--date", type=date.fromisoformat, help="jour à collecter (défaut : J-3, en UTC)")
    when.add_argument("--since", type=date.fromisoformat, help="premier jour d'une plage (historique, rattrapage)")
    parser.add_argument("--until", type=date.fromisoformat, help="dernier jour de la plage (défaut : J-3)")
    parser.add_argument("--dry-run", action="store_true", help="affiche les papiers triés par votes, n'écrit rien")
    args = parser.parse_args()

    lag_day = default_day()
    if args.until and not args.since:
        parser.error("--until s'utilise avec --since")
    try:
        days = days_between(args.since, args.until or lag_day) if args.since else [args.date or lag_day]
    except ValueError as e:
        parser.error(str(e))
    if days[-1] > lag_day:
        print(f"⚠ {days[-1]} est plus récent que J-3 ({lag_day}) : les votes seront lus trop tôt, "
              "puis figés en base.", file=sys.stderr)

    from processing.clean import MIN_UPVOTES
    threshold = MIN_UPVOTES.get(SOURCE, 0)

    if args.dry_run:
        collected = []
        for day, articles in iter_days(days):
            print(day_line(day, articles, threshold))
            collected.extend(articles)
        if collected:
            print()
            print("\n".join(ranked_lines(collected, threshold)))
        selected = sum((a["upvotes"] or 0) >= threshold for a in collected)
        print(f"\nTotal : {len(collected)} papiers sur {len(days)} jour(s), "
              f"dont {selected} à {threshold} votes ou plus.")
        print("(dry-run : rien n'a été écrit dans Neon)")
        return

    from core.db import get_connection, insert_raw_articles

    total = new = 0
    with get_connection() as conn:
        for day, articles in iter_days(days):
            inserted = insert_raw_articles(SOURCE, articles, conn) if articles else 0
            conn.commit()  # jour par jour : un historique interrompu ne perd rien
            print(day_line(day, articles, threshold, inserted))
            total, new = total + len(articles), new + inserted
    print(f"\n{new} nouveaux en base, {total - new} déjà présents "
          f"({total} papiers sur {len(days)} jour(s)).")


if __name__ == "__main__":
    main()
