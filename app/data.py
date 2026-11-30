"""Lecture des données pour l'interface, via l'API FastAPI (api/main.py).

Le front ne parle plus directement à Neon : il appelle l'API, qui lit la base.
L'adresse de l'API se lit dans la variable API_URL du fichier .env
(par défaut http://localhost:8000, l'adresse de `uvicorn api.main:app`).
"""
import os
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = 30  # secondes

COLUMNS = ["id", "title", "abstract", "summary", "theme", "url",
           "published_at", "primary_category", "source"]


class ApiError(RuntimeError):
    """L'API est injoignable ou renvoie une erreur ; le message s'affiche tel quel dans le front."""


def call_api(path, method="GET", json=None, **params):
    """Appelle l'API ; renvoie le JSON. Lève ApiError avec un message clair en cas d'échec."""
    try:
        response = requests.request(method, f"{API_URL}{path}", params=params, json=json,
                                    timeout=TIMEOUT)
    except requests.RequestException as err:
        raise ApiError(f"L'API ne répond pas ({API_URL}). Lancez-la avec "
                       f"`uvicorn api.main:app`, ou vérifiez API_URL dans le .env.") from err
    if not response.ok:
        raise ApiError(f"L'API a renvoyé une erreur {response.status_code} sur {path}.")
    return response.json()


def ask_radar(question, user_id=None):
    """POST /chat : réponse du radar et ses sources. Délai plus long que les GET : le 1er appel charge
    le modèle d'embeddings (~15 s). En cas d'échec, ApiError porte le message de l'API (ex. clé absente)."""
    try:
        response = requests.post(f"{API_URL}/chat", json={"question": question, "user_id": user_id},
                                 timeout=60)
    except requests.RequestException as err:
        raise ApiError(f"L'API ne répond pas ({API_URL}). Réessayez dans un instant.") from err
    if not response.ok:
        detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else None
        raise ApiError(detail if isinstance(detail, str) else f"L'API a renvoyé une erreur {response.status_code}.")
    return response.json()


def to_frame(rows, columns=COLUMNS):
    df = pd.DataFrame(rows, columns=columns)
    # Une colonne qui mélange texte et vides (summary : seuls les papiers HF ont une fiche) reçoit
    # NaN pour les vides. NaN passe pour vrai dans « summary or abstract » : on remet None.
    text = [c for c in COLUMNS if c not in ("id", "published_at")]
    df[text] = df[text].astype(object).where(df[text].notna(), None)
    # le JSON transporte les dates en texte : on les remet en dates
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def load_articles(days=None):
    """Articles nettoyés, du plus récent au plus ancien. days=None : tout."""
    params = {"days": days} if days else {}
    return to_frame(call_api("/articles", **params))


def load_for_you(user_id, days=None):
    """Fil « Pour vous » : articles triés par proximité avec le profil, colonne score en plus
    (similarité cosinus, 1 = identique). Les articles 👎 n'y sont pas."""
    params = {"days": days} if days else {}
    return to_frame(call_api(f"/users/{user_id}/feed", **params), COLUMNS + ["score"])


def load_votes(user_id):
    """{article_id: 'like' | 'dislike'}"""
    return {int(k): v for k, v in call_api(f"/users/{user_id}/votes").items()}


def send_vote(user_id, article_id, vote):
    """👍 / 👎 ; recliquer sur le même vote l'annule. Renvoie le vote en place (ou None)."""
    body = {"article_id": int(article_id), "vote": vote}
    return call_api(f"/users/{user_id}/votes", method="POST", json=body)["vote"]


def click_url(article_id, user_id):
    """Lien des cartes : passe par l'API, qui note le clic puis redirige vers la source."""
    return f"{API_URL}/go/{int(article_id)}?user_id={int(user_id)}"


def load_stats():
    stats = call_api("/stats")
    if stats.get("last_fetch"):
        stats["last_fetch"] = datetime.fromisoformat(stats["last_fetch"])
    return stats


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
