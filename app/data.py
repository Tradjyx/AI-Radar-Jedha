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


def call_api(path, **params):
    """GET sur l'API ; renvoie le JSON. Lève ApiError avec un message clair en cas d'échec."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
    except requests.RequestException as err:
        raise ApiError(f"L'API ne répond pas ({API_URL}). Lancez-la avec "
                       f"`uvicorn api.main:app`, ou vérifiez API_URL dans le .env.") from err
    if not response.ok:
        raise ApiError(f"L'API a renvoyé une erreur {response.status_code} sur {path}.")
    return response.json()


def ask_radar(question):
    """POST /chat : réponse du radar à une question, avec ses sources. Le délai est plus long que
    pour les GET : le premier appel charge le modèle d'embeddings (~15 s). En cas d'échec,
    ApiError porte le message de l'API (ex. clé OpenRouter absente)."""
    try:
        response = requests.post(f"{API_URL}/chat", json={"question": question}, timeout=60)
    except requests.RequestException as err:
        raise ApiError(f"L'API ne répond pas ({API_URL}). Réessayez dans un instant.") from err
    if not response.ok:
        detail = response.json().get("detail") if "json" in response.headers.get("content-type", "") else None
        raise ApiError(detail if isinstance(detail, str) else f"L'API a renvoyé une erreur {response.status_code}.")
    return response.json()


def load_articles(days=None):
    """Articles nettoyés, du plus récent au plus ancien. days=None : tout."""
    params = {"days": days} if days else {}
    df = pd.DataFrame(call_api("/articles", **params), columns=COLUMNS)
    # Une colonne qui mélange texte et vides (summary : seuls les papiers HF ont une fiche) reçoit
    # NaN pour les vides. NaN passe pour vrai dans « summary or abstract » : on remet None.
    text = [c for c in COLUMNS if c not in ("id", "published_at")]
    df[text] = df[text].astype(object).where(df[text].notna(), None)
    # le JSON transporte les dates en texte : on les remet en dates
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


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
