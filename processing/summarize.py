"""Fiches en français : titre + abstract d'un article -> articles.summary, écrites par un LLM.

Le front affiche la fiche à la place de l'abstract anglais. La consigne donnée au LLM est dans
processing/fiche_prompt.txt. Le LLM est appelé via OpenRouter, avec la clé OPENROUTER_API_KEY
du .env ; SUMMARY_MODEL permet de changer de modèle.

    python -m processing.summarize --dry-run --limit 20   # affiche 20 fiches, n'écrit rien (appels payants)
    python -m processing.summarize                        # écrit les fiches manquantes des papiers HF
    python -m processing.summarize --all                  # refait toutes les fiches (consigne changée)
"""
import argparse
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from processing.clean import detect_language

load_dotenv()  # avant de lire SUMMARY_MODEL (et OPENROUTER_API_KEY) dans le .env
MODEL = os.getenv("SUMMARY_MODEL") or "qwen/qwen3.7-flash"
PROMPT = Path(__file__).with_name("fiche_prompt.txt").read_text()
PROMPT_VERSION = 4  # à augmenter quand on change fiche_prompt.txt (puis lancer --all)
METHOD = f"{MODEL} · prompt-v{PROMPT_VERSION}"  # noté dans articles.summary_method
MAX_CHARS = 320     # au-delà, la carte du fil coupe le texte (short_text dans app/streamlit_app.py)
RETRY = ("Cette fiche ne respecte pas le format : exactement deux phrases, 320 caractères au plus, "
         "la seconde commençant par « Utile pour » ou « Utile aux ». Réécris-la.")


def ask_llm(title, abstract, rejected=None):
    """Demande une fiche à OpenRouter et renvoie (fiche, coût en $).

    `rejected` : une fiche refusée, renvoyée au modèle pour qu'il la corrige.
    Si le service ne répond pas ou est saturé, on réessaie 2 fois ; une autre erreur
    (clé refusée, crédit épuisé) arrête tout."""
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": f"Titre : {title}\n\nAbstract : {abstract}"}]
    if rejected:
        messages += [{"role": "assistant", "content": rejected}, {"role": "user", "content": RETRY}]
    for attempt in range(3):
        if attempt:
            time.sleep(5 * attempt)
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json={"model": MODEL, "messages": messages, "max_tokens": 300,
                      "reasoning": {"enabled": False},  # sinon Qwen réfléchit trop et coupe la fiche
                      "usage": {"include": True}},      # coût réel de l'appel dans usage.cost
                timeout=60,
            )
        except requests.RequestException:
            continue  # réseau : on réessaie
        if response.status_code in (429, 500, 502, 503, 504):
            continue  # service saturé : on réessaie
        response.raise_for_status()
        data = response.json()
        fiche = " ".join(data["choices"][0]["message"]["content"].split())
        return fiche, data["usage"]["cost"]
    raise RuntimeError("OpenRouter ne répond pas après 3 essais")


def is_valid(fiche):
    """Deux phrases, la 2e commence par « Utile » (le public visé), tient dans la carte du fil,
    et n'est pas en anglais."""
    phrases = re.split(r"(?<=[.!?])\s+", fiche)
    return (len(phrases) == 2 and phrases[1].startswith("Utile")
            and len(fiche) <= MAX_CHARS and detect_language(fiche) != "en")


def summarize(conn, source="huggingface", limit=None, dry_run=False, redo_all=False):
    """Écrit les fiches manquantes des articles de `source` et renvoie un bilan.

    Une fiche hors format est redemandée une fois. Si elle l'est encore, l'article garde un
    summary vide (le front affiche l'abstract) et sera retenté au prochain passage."""
    rows = conn.execute(
        "SELECT a.id, a.title, a.abstract FROM articles a JOIN raw_articles r ON r.id = a.raw_id "
        "WHERE r.source = %(source)s AND a.abstract <> '' "
        + ("" if redo_all else "AND a.summary IS NULL ")
        + "ORDER BY a.id LIMIT %(limit)s",
        {"source": source, "limit": limit},
    ).fetchall()

    report = {"articles": len(rows), "written": 0, "rejected": [], "cost": 0.0}
    for row in rows:
        fiche, cost = ask_llm(row["title"], row["abstract"])
        if not is_valid(fiche):  # une deuxième chance
            fiche, cost2 = ask_llm(row["title"], row["abstract"], rejected=fiche)
            cost += cost2
        report["cost"] += cost
        ok = is_valid(fiche)
        if not ok:
            report["rejected"].append(row["title"])
        if dry_run:
            print(f"\n{'✓' if ok else '✗'} [{row['id']}] {row['title']}\n  {fiche}")
        elif ok:
            conn.execute("UPDATE articles SET summary = %s, summary_method = %s, summarized_at = now() "
                         "WHERE id = %s", (fiche, METHOD, row["id"]))
            conn.commit()  # fiche par fiche : un arrêt ne perd rien de ce qui a été payé
            report["written"] += 1
    return report


def main():
    parser = argparse.ArgumentParser(description="Fiches en français -> articles.summary")
    parser.add_argument("--source", default="huggingface", help="source des articles (défaut : huggingface)")
    parser.add_argument("--limit", type=int, help="au plus N articles")
    parser.add_argument("--all", action="store_true", help="refait aussi les fiches existantes")
    parser.add_argument("--dry-run", action="store_true", help="affiche les fiches sans les écrire")
    args = parser.parse_args()

    from core.db import get_connection  # charge aussi le .env

    with get_connection() as conn:
        report = summarize(conn, args.source, args.limit, args.dry_run, args.all)
    print(f"\n{report['articles']} articles, {report['written']} fiches écrites, "
          f"{len(report['rejected'])} hors format, coût {report['cost']:.4f} $")
    for title in report["rejected"]:
        print("  ✗", title[:80])


if __name__ == "__main__":
    main()
