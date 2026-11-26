"""Appel à un LLM via OpenRouter (fiches et chat), avec la clé OPENROUTER_API_KEY du .env."""
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()
URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(RuntimeError):
    """OpenRouter ne répond pas, même après plusieurs essais."""


def ask(model, messages, max_tokens):
    """Envoie les messages au modèle et renvoie (texte, coût en $). Si le service ne répond pas
    ou est saturé, on réessaie 2 fois ; une autre erreur (clé refusée, crédit épuisé) arrête tout."""
    for attempt in range(3):
        if attempt:
            time.sleep(5 * attempt)
        try:
            response = requests.post(
                URL,
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                json={"model": model, "messages": messages, "max_tokens": max_tokens,
                      "reasoning": {"enabled": False},  # sinon Qwen réfléchit trop et coupe sa réponse
                      "usage": {"include": True}},      # coût réel de l'appel dans usage.cost
                timeout=60,
            )
        except requests.RequestException:
            continue  # réseau : on réessaie
        if response.status_code in (429, 500, 502, 503, 504):
            continue  # service saturé : on réessaie
        response.raise_for_status()
        data = response.json()
        if not data["choices"][0]["message"]["content"]:  # réponse filtrée ou vide
            raise LLMError("OpenRouter a renvoyé une réponse vide")
        return data["choices"][0]["message"]["content"], data["usage"]["cost"]
    raise LLMError("OpenRouter ne répond pas après 3 essais")
