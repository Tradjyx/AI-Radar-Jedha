"""Fiches en français : articles (titre + abstract) -> articles.summary, écrites par un LLM.

Chaque article reçoit une fiche de deux phrases en français : ce que le papier apporte, puis à
qui il sert. Le front l'affiche à la place de l'abstract anglais (app/streamlit_app.py, `card`).
Le LLM est appelé via OpenRouter, avec la clé OPENROUTER_API_KEY du .env ; le modèle se change
avec la variable SUMMARY_MODEL (défaut : DEFAULT_MODEL).

Traçabilité : chaque fiche note sa méthode dans articles.summary_method (« modèle · version de la
consigne ») et sa date dans articles.summarized_at. Un article est à résumer s'il n'a pas de fiche,
ou si sa fiche vient d'une autre méthode. Changer de modèle ou de PROMPT_VERSION fait donc refaire
toutes les fiches de la source au passage suivant (environ 0,02 $ pour 465 papiers HF).

Contrôle : une fiche de plus de MAX_WORDS mots, ou que detect_language (processing/clean.py) ne
reconnaît pas comme du français, est redemandée une fois. Si elle échoue encore, l'article est
compté en échec et garde un summary vide : le front affiche alors l'abstract, et l'article sera
retenté au passage suivant.

Exemples :
    python -m processing.summarize --dry-run               # compte les articles à résumer, aucun appel
    python -m processing.summarize --dry-run --sample 20   # 20 fiches d'essai (appels payants), n'écrit rien
    python -m processing.summarize --dry-run --ids 12,345  # rejoue l'essai sur ces articles précis
    python -m processing.summarize --limit 20              # résume les 20 premiers articles à résumer
    python -m processing.summarize                         # résume tous les papiers HF à résumer
    python -m processing.summarize --source arxiv          # une autre source (arXiv : décision d'équipe en attente)
"""
import argparse
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from processing.clean import detect_language

DEFAULT_MODEL = "qwen/qwen3.7-flash"
# À changer à chaque modification de SYSTEM_PROMPT : les fiches d'une autre version seront refaites.
PROMPT_VERSION = "prompt-v1"
# arXiv n'est pas résumé tant que l'équipe n'a pas décidé s'il reste dans le fil.
DEFAULT_SOURCE = "huggingface"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT = 60        # secondes par appel
RETRIES = 2         # nouvelles tentatives sur 429 / 5xx / erreur réseau
RETRY_WAIT = 5      # secondes d'attente, multipliées par le numéro de la tentative
RETRY_STATUS = {429, 500, 502, 503, 504}
# Clé absente ou invalide (401), crédit ou plafond épuisé (402), accès refusé (403) : tous les
# appels suivants échoueraient aussi, on arrête le run.
FATAL_STATUS = {401, 402, 403}
MAX_TOKENS = 300    # une fiche fait environ 100 tokens : borne le coût d'une réponse qui dérape
TEMPERATURE = 0.3
MAX_WORKERS = 4     # appels en parallèle

MAX_WORDS = 60      # contrôle automatique ; la consigne en demande 50, la marge évite de redemander pour 51
CARD_LIMIT = 320    # caractères affichés par la carte du fil (short_text dans app/streamlit_app.py)
SAMPLE_SEED = 2026  # graine fixe : --sample tire les mêmes articles tant que la base ne change pas
# Formule LaTeX dans le texte d'origine (\alpha, \(…\), $…$), pour varier l'échantillon
LATEX_PATTERN = r"\\[a-zA-Z(\[]|\$[^$]+\$"

SYSTEM_PROMPT = """\
Tu rédiges des fiches de veille sur l'intelligence artificielle pour des lecteurs francophones \
(développeurs, data scientists, curieux). À partir du titre et de l'abstract d'un papier de \
recherche, écris une fiche de 2 phrases en français, 50 mots au plus.

Phrase 1 : ce que le papier apporte de nouveau.
Phrase 2 : à qui il sert, ou à quoi il sert concrètement.

Règles :
- Écris en français. Garde en anglais seulement les noms propres (modèles, jeux de données, \
benchmarks, logiciels) et les termes techniques sans équivalent français courant (par exemple \
fine-tuning, prompt, token). Traduis tout le reste : « findings » devient « résultats », \
« reasoning » devient « raisonnement ».
- N'écris aucun chiffre qui ne figure pas dans l'abstract.
- Pas de superlatif (révolutionnaire, remarquable, inédit…).
- Pas de formule d'introduction (« Ce papier », « Les auteurs », « Voici ») : commence \
directement par l'apport.
- Réponds uniquement avec le texte de la fiche : ni titre, ni guillemets, ni mise en forme."""

# Deuxième essai : le modèle voit sa première fiche et ce qui ne va pas.
RETRY_PROMPT = ("Cette fiche ne respecte pas la consigne ({issues}). Réécris-la : 2 phrases en "
                "français, 50 mots au plus, uniquement le texte de la fiche.")

UPDATE_SQL = ("UPDATE articles SET summary = %(summary)s, summary_method = %(method)s, "
              "summarized_at = now() WHERE id = %(id)s")


def current_model():
    """Modèle de SUMMARY_MODEL ; une valeur vide (copie de .env.exemple) vaut DEFAULT_MODEL."""
    return os.getenv("SUMMARY_MODEL") or DEFAULT_MODEL


def summary_method(model):
    """Valeur de articles.summary_method : « modèle · version de la consigne »."""
    return f"{model} · {PROMPT_VERSION}"


def build_messages(title, abstract):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Titre : {title}\n\nAbstract : {abstract}"}]


def tidy(text):
    """Espaces normalisés, guillemets englobants retirés (le modèle en ajoute parfois)."""
    text = " ".join((text or "").split())
    if len(text) >= 2 and text[0] in "«\"“" and text[-1] in "»\"”":
        text = text[1:-1].strip()
    return text


def check_summary(text, finish_reason=None):
    """Raisons de refuser une fiche (liste vide = fiche acceptée)."""
    if not text:
        return ["réponse vide"]
    issues = []
    if finish_reason == "length":
        issues.append("réponse tronquée")
    if len(text.split()) > MAX_WORDS:
        issues.append(f"plus de {MAX_WORDS} mots")
    lang = detect_language(text)
    if lang is None:  # moins de 20 mots, ou aucun mot courant reconnu
        issues.append("langue non reconnue")
    elif lang != "fr":
        issues.append(f"pas en français ({lang})")
    return issues


# --- Appel au LLM ----------------------------------------------------------------------------

class LLMError(Exception):
    """Échec d'un appel pour un article : il est compté, les autres continuent."""


class RetryableError(LLMError):
    """Échec passager (429, 5xx, réseau, réponse illisible) : on réessaie."""


class FatalLLMError(LLMError):
    """Échec qui touchera tous les appels (clé, crédit) : le run s'arrête."""


def error_message(response):
    """Message d'erreur renvoyé par OpenRouter (jamais la clé, qui n'est pas dans la réponse)."""
    try:
        return str(response.json()["error"]["message"])[:200]
    except (ValueError, KeyError, TypeError):
        return (getattr(response, "text", "") or "")[:200]


class OpenRouterClient:
    """Client minimal de l'API chat d'OpenRouter. `post` et `sleep` sont remplaçables (tests)."""

    def __init__(self, api_key=None, model=None, post=None, sleep=time.sleep):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise FatalLLMError("OPENROUTER_API_KEY est absente : l'ajouter dans le fichier .env")
        self.model = model or current_model()
        self.post = post or requests.post
        self.sleep = sleep

    def complete(self, messages):
        """Renvoie {text, finish_reason, prompt_tokens, completion_tokens, cost}."""
        payload = {
            "model": self.model,
            "messages": messages,
            # sans cela, Qwen 3.7 Flash dépense ses tokens à réfléchir et la fiche est tronquée
            "reasoning": {"enabled": False},
            "usage": {"include": True},  # coût réel de l'appel dans usage.cost
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
        }
        error = None
        for attempt in range(RETRIES + 1):
            if attempt:
                self.sleep(RETRY_WAIT * attempt)
            try:
                return self._call(payload)
            except RetryableError as e:
                error = e
        raise LLMError(f"{error} (après {RETRIES + 1} essais)")

    def _call(self, payload):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            response = self.post(OPENROUTER_URL, json=payload, headers=headers, timeout=TIMEOUT)
        except (requests.ConnectionError, requests.Timeout) as e:
            raise RetryableError(f"erreur réseau ({type(e).__name__})") from None
        status = response.status_code
        if status in FATAL_STATUS:
            raise FatalLLMError(f"OpenRouter refuse l'appel (HTTP {status}) : {error_message(response)}")
        if status in RETRY_STATUS:
            raise RetryableError(f"HTTP {status}")
        if status >= 400:
            raise LLMError(f"HTTP {status} : {error_message(response)}")
        try:
            data = response.json()
            choice = data["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            # OpenRouter peut répondre 200 avec {"error": …} quand le fournisseur échoue
            raise RetryableError(f"réponse inattendue : {error_message(response)}") from None
        usage = data.get("usage") or {}
        return {
            "text": (choice.get("message") or {}).get("content") or "",
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens") or 0,
            "completion_tokens": usage.get("completion_tokens") or 0,
            "cost": usage.get("cost") or 0.0,
        }


def summarize_article(client, article):
    """Fiche d'un article, redemandée une fois si elle est hors gabarit.

    Renvoie un dict : `summary` (None en cas d'échec), `text` (dernière réponse, même refusée),
    `issues` (raisons de l'échec), tokens et coût cumulés sur les essais."""
    result = {"id": article["id"], "title": article["title"], "summary": None, "text": "",
              "issues": [], "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
    messages = build_messages(article["title"], article["abstract"])
    for _ in range(2):
        try:
            reply = client.complete(messages)
        except FatalLLMError:
            raise
        except LLMError as e:
            result["issues"] = [f"appel en échec : {e}"]
            return result
        for key in ("prompt_tokens", "completion_tokens", "cost"):
            result[key] += reply[key]
        text = tidy(reply["text"])
        result["text"], result["issues"] = text, check_summary(text, reply["finish_reason"])
        if not result["issues"]:
            result["summary"] = text
            return result
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": RETRY_PROMPT.format(issues="; ".join(result["issues"]))},
        ]
    return result


# --- Sélection des articles ------------------------------------------------------------------

def select_articles(conn, source=DEFAULT_SOURCE, method=None, pending_only=True, limit=None,
                    ids=None):
    """Articles avec un abstract, de la source donnée (ou d'`ids` précis, toutes sources).

    pending_only : seulement ceux sans fiche ou dont la fiche vient d'une autre méthode.
    Sans pending_only, la requête ne lit pas les colonnes de traçabilité : l'essai (--sample)
    marche donc avant leur création dans Neon."""
    filters, params = ["coalesce(a.abstract, '') <> ''"], {"latex": LATEX_PATTERN}
    if ids:
        filters.append("a.id = ANY(%(ids)s)")
        params["ids"] = list(ids)
    else:
        filters.append("r.source = %(source)s")
        params["source"] = source
    if pending_only:
        filters.append("(coalesce(a.summary, '') = '' OR a.summary_method IS DISTINCT FROM %(method)s)")
        params["method"] = method
    sql = ("SELECT a.id, a.title, a.abstract, a.theme, r.source, "
           "(r.payload ->> 'content') ~ %(latex)s AS has_latex "
           "FROM articles a JOIN raw_articles r ON r.id = a.raw_id "
           "WHERE " + " AND ".join(filters) + " ORDER BY a.id")
    if limit:
        sql += " LIMIT %(limit)s"
        params["limit"] = limit
    return conn.execute(sql, params).fetchall()


def pick_sample(rows, n, seed=SAMPLE_SEED):
    """n articles variés, toujours les mêmes pour une même base et une même graine.

    Un article avec une formule LaTeX dans son texte d'origine, 3 parmi le quart des abstracts
    les plus courts, 3 parmi le quart des plus longs, puis les autres en tournant sur les thèmes.
    Sert à comparer deux versions de la consigne sur les mêmes articles."""
    pool = sorted(rows, key=lambda r: r["id"])
    if len(pool) <= n:
        return pool
    rng = random.Random(seed)
    lengths = sorted(len(r["abstract"]) for r in pool)
    short_max, long_min = lengths[len(pool) // 4], lengths[3 * len(pool) // 4]
    chosen = {}

    def take(candidates, k):
        candidates = [r for r in candidates if r["id"] not in chosen]
        for r in rng.sample(candidates, min(k, n - len(chosen), len(candidates))):
            chosen[r["id"]] = r

    take([r for r in pool if r["has_latex"]], 1)
    take([r for r in pool if len(r["abstract"]) <= short_max], 3)
    take([r for r in pool if len(r["abstract"]) >= long_min], 3)
    by_theme = {}
    for r in pool:
        by_theme.setdefault(r["theme"] or "", []).append(r)
    queues = [rng.sample(by_theme[t], len(by_theme[t])) for t in sorted(by_theme)]
    while len(chosen) < n and any(queues):
        for queue in queues:
            while queue and queue[0]["id"] in chosen:
                queue.pop(0)
            if queue and len(chosen) < n:
                r = queue.pop(0)
                chosen[r["id"]] = r
    return sorted(chosen.values(), key=lambda r: r["id"])


# --- Traitement ------------------------------------------------------------------------------

def process(conn, client=None, source=DEFAULT_SOURCE, reprocess_all=False, limit=None,
            dry_run=False, sample=None, ids=None, log=print):
    """Écrit les fiches manquantes. Renvoie un bilan (dict).

    - dry_run seul : compte les articles à résumer, sans appel au LLM ;
    - dry_run avec sample (N articles variés) ou ids : appelle le LLM, n'écrit rien (essai) ;
    - sinon : résume et écrit chaque fiche acceptée (commit à chaque article : un chargement
      interrompu ne perd rien de ce qui a été payé).
    `client` : un OpenRouterClient (créé ici s'il manque et qu'un appel est nécessaire).
    Lève FatalLLMError si la clé est absente ou refusée."""
    trial = dry_run and bool(sample or ids)
    calls = trial or not dry_run
    if calls and client is None:
        client = OpenRouterClient()
    method = summary_method(client.model if client else current_model())
    rows = select_articles(conn, source, method, pending_only=not (reprocess_all or trial),
                           limit=None if trial else limit, ids=ids)
    if trial and sample and not ids:
        rows = pick_sample(rows, sample)

    report = {"selected": len(rows), "attempted": 0, "ok": 0, "written": 0, "method": method,
              "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0,
              "failures": [], "results": [], "articles": rows}
    if not calls or not rows:
        return report

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(summarize_article, client, row) for row in rows]
        try:
            for future in as_completed(futures):
                result = future.result()
                report["attempted"] += 1
                report["results"].append(result)
                for key in ("prompt_tokens", "completion_tokens", "cost"):
                    report[key] += result[key]
                if result["summary"] is None:
                    report["failures"].append((result["title"], result["issues"]))
                else:
                    report["ok"] += 1
                    if not dry_run:
                        # écriture dans ce fil-ci : la connexion n'est pas partagée entre les fils
                        conn.execute(UPDATE_SQL, {"id": result["id"], "summary": result["summary"],
                                                  "method": method})
                        conn.commit()
                        report["written"] += 1
                if report["attempted"] % 25 == 0:
                    log(f"… {report['attempted']}/{len(rows)} articles traités, "
                        f"{report['written']} fiches écrites")
        except FatalLLMError:
            # les fiches déjà écrites sont committées ; on n'attend pas les articles restants
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    order = {row["id"]: i for i, row in enumerate(rows)}
    report["results"].sort(key=lambda r: order[r["id"]])
    return report


def run_failed(report):
    """Vrai si des articles ont été envoyés au LLM et qu'aucun n'a abouti (service en panne…)."""
    return report["attempted"] > 0 and report["ok"] == 0


def failure_counts(failures):
    """{raison: nombre d'articles}, du plus fréquent au moins fréquent."""
    return dict(Counter(issue for _, issues in failures for issue in issues).most_common())


def money(cost):
    return f"{cost:.5f}".replace(".", ",") + " $"


def report_lines(report, dry_run=False):
    """Bilan lisible, pour la ligne de commande et le journal Airflow."""
    if dry_run and not report["attempted"]:
        return [f"{report['selected']} articles à résumer (méthode : {report['method']})",
                "(dry-run : aucun appel au LLM, rien n'a été écrit)"]
    lines = [f"{report['selected']} articles sélectionnés, {report['ok']} fiches acceptées, "
             f"{report['written']} écrites, {len(report['failures'])} échecs",
             f"{report['prompt_tokens']} tokens en entrée, {report['completion_tokens']} en sortie, "
             f"coût {money(report['cost'])} (méthode : {report['method']})"]
    if report["failures"]:
        lines.append("Échecs par raison : " + ", ".join(
            f"{reason} {n}" for reason, n in failure_counts(report["failures"]).items()))
        for title, issues in report["failures"][:20]:
            lines.append(f"  ✗ {' '.join(title.split())[:70]} -> {', '.join(issues)}")
    if dry_run:
        lines.append("(dry-run : rien n'a été écrit dans Neon)")
    return lines


def trial_lines(report):
    """Fiches d'essai, une par article, pour les relire avec la grille de validation."""
    rows_by_id = {row["id"]: row for row in report["articles"]}
    lines = []
    for r in report["results"]:
        row, text = rows_by_id[r["id"]], r["text"]
        abstract = " ".join(row["abstract"].split())
        flag = "✓" if r["summary"] else "✗ " + ", ".join(r["issues"])
        lines += [f"\n■ [{r['id']} · {row['theme']} · abstract {len(abstract)} car."
                  f"{' · LaTeX' if row['has_latex'] else ''}] {' '.join(row['title'].split())}",
                  f"  abstract : {abstract[:300]}{'…' if len(abstract) > 300 else ''}",
                  f"  fiche ({len(text.split())} mots, {len(text)} car., "
                  f"langue {detect_language(text)}) {flag}",
                  f"  {text}"]
    too_long = sum(len(r["text"]) > CARD_LIMIT for r in report["results"])
    lines += ["", f"{too_long} fiche(s) sur {len(report['results'])} dépassent {CARD_LIMIT} caractères "
                  "(coupées par « … » dans la carte du fil)",
              "Ids (pour rejouer : --dry-run --ids) : " + ",".join(str(r["id"]) for r in report["results"])]
    return lines


# --- Script ----------------------------------------------------------------------------------

def parse_ids(value):
    try:
        return [int(x) for x in value.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError("ids entiers séparés par des virgules, ex. 12,345") from None


def main():
    parser = argparse.ArgumentParser(description="Fiches en français -> articles.summary (LLM via OpenRouter)")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help=f"source des articles (défaut : {DEFAULT_SOURCE})")
    parser.add_argument("--limit", type=int, help="résume au plus N articles")
    parser.add_argument("--all", action="store_true",
                        help="refait aussi les fiches déjà écrites avec la méthode courante")
    parser.add_argument("--dry-run", action="store_true",
                        help="n'écrit rien ; sans --sample ni --ids, compte seulement (aucun appel)")
    parser.add_argument("--sample", type=int, metavar="N",
                        help="avec --dry-run : N fiches d'essai sur des articles variés (appels payants)")
    parser.add_argument("--ids", type=parse_ids, help="ids d'articles séparés par des virgules (remplace --source)")
    args = parser.parse_args()
    if args.sample and not args.dry_run:
        parser.error("--sample s'utilise avec --dry-run (essai sans écriture)")
    if args.sample and args.ids:
        parser.error("--sample ou --ids, pas les deux")

    from core.db import get_connection  # charge aussi le .env (DATABASE_URL, OPENROUTER_API_KEY)

    started = time.time()
    try:
        with get_connection() as conn:
            report = process(conn, source=args.source, reprocess_all=args.all, limit=args.limit,
                             dry_run=args.dry_run, sample=args.sample, ids=args.ids)
    except FatalLLMError as e:
        sys.exit(f"Arrêt : {e}")
    if report["attempted"] and args.dry_run:
        print("\n".join(trial_lines(report)) + "\n")
    print("\n".join(report_lines(report, args.dry_run)))
    if report["attempted"]:
        print(f"Durée : {time.time() - started:.0f} s")
    if run_failed(report):
        sys.exit("Aucune fiche n'a abouti : vérifier la clé, le modèle ou l'état d'OpenRouter")


if __name__ == "__main__":
    main()
