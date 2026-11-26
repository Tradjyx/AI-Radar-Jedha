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
# (Mêmes noms et garde-fous que le collecteur de texte intégral du chantier data lake,
# ingestion/fulltext.py, pas encore sur dev.)
HF_PAGE_SIZE = 100
MAX_HF_PAGES = 20   # 2 000 papiers par jour : au-delà, la pagination est suspecte
# Le DAG reprend au lendemain du dernier jour en base ; au-delà, rattrapage à la main (--since)
MAX_CATCHUP_DAYS = 14
PAUSE = 1.0         # secondes entre deux appels, par politesse envers l'API
RETRIES = 2         # nouvelles tentatives sur 429 / 5xx ou erreur réseau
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
    """Une page de l'API pour un jour. Réessaie sur 429 / 5xx et sur erreur réseau.
    Renvoie None pour une erreur 4xx (hors 429) après la 1re page : c'est la fin de la liste."""
    get = get or requests.get
    params = {"date": day.isoformat(), "limit": HF_PAGE_SIZE, "p": page}
    for attempt in range(RETRIES + 1):
        try:
            response = get(HF_URL, params=params, headers=HEADERS, timeout=30)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == RETRIES:
                raise
            sleep(RETRY_WAIT * (attempt + 1))
            continue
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
    ou une erreur 4xx après la 1re page marquent la fin de la liste, avec un avertissement
    (la liste peut être incomplète) ; au-delà de MAX_HF_PAGES, c'est une erreur.
    Un papier sans id est ignoré (raw_articles le rejetterait)."""
    items = {}
    for page in range(MAX_HF_PAGES):
        if page:
            sleep(PAUSE)
        # on n'arrive à page >= 1 qu'après une page pleine : un arrêt ici peut tronquer le jour
        batch = fetch_page(day, page, get, sleep)
        if batch is None:
            warn(f"Hugging Face {day} : erreur 4xx sur la page {page}, liste peut-être incomplète")
            break
        ids = {pid for pid in map(paper_id_of, batch) if pid}
        if page and batch and ids <= items.keys():
            warn(f"Hugging Face {day} : la page {page} répète les précédentes (`p` ignoré ?), "
                 "liste peut-être incomplète")
            break
        for item in batch:
            pid = paper_id_of(item)
            if not pid:
                warn(f"Hugging Face {day} : un papier sans id ignoré")
                continue
            # un papier qui change de page entre deux appels ne doit pas compter deux fois
            items.setdefault(pid, item)
        if len(batch) < HF_PAGE_SIZE:
            break
    else:
        raise RuntimeError(f"Hugging Face {day} : plus de {MAX_HF_PAGES} pages, pagination suspecte")
    return list(items.values())


def paper_id_of(item):
    return (item.get("paper") or {}).get("id")


def warn(message):
    print(f"⚠ {message}", file=sys.stderr)


def iter_days(days, get=None, sleep=time.sleep):
    """Pour chaque jour, dans l'ordre : (jour, payloads). Une pause de PAUSE s entre deux appels."""
    for i, day in enumerate(days):
        if i:
            sleep(PAUSE)
        yield day, [to_article(item, day) for item in fetch_day(day, get, sleep)]


def fetch_huggingface(days=None, get=None, sleep=time.sleep):
    """Payloads des jours demandés (par défaut le seul jour J-3), un appel à l'API par jour."""
    days = [default_day()] if days is None else days
    return [a for _, articles in iter_days(days, get, sleep) for a in articles]


def last_collected_day(conn):
    """Dernier jour HF (`hf_date`) présent dans raw_articles, ou None."""
    row = conn.execute("SELECT max(payload->>'hf_date') AS day FROM raw_articles WHERE source = %s",
                       [SOURCE]).fetchone()
    return date.fromisoformat(row["day"]) if row and row["day"] else None


def days_to_collect(last_day, lag_day=None):
    """Jours que le DAG collecte : du lendemain du dernier jour en base jusqu'à J-3.

    Un passage manqué (Airflow éteint) est ainsi rattrapé au suivant, et un jour vide
    (week-end, réponse vide passagère) est relu tant qu'aucun jour plus récent n'est en base.
    Au plus MAX_CATCHUP_DAYS jours ; base vide ou déjà à jour : J-3 seul (0 nouveau)."""
    lag_day = lag_day or default_day()
    if last_day is None or last_day >= lag_day:
        return [lag_day]
    start = max(last_day + timedelta(days=1), lag_day - timedelta(days=MAX_CATCHUP_DAYS - 1))
    return days_between(start, lag_day)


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
    if args.since and not args.until and args.since > lag_day:
        parser.error(f"--since ({args.since}) est après J-3 ({lag_day}), la fin par défaut : "
                     "préciser --until")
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
