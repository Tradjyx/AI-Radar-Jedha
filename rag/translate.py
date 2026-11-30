"""Traduit la question en anglais avant la recherche.

Les articles sont en anglais et le modèle d'embeddings fait un meilleur lien entre deux textes
dans la même langue : la même question donne des scores plus hauts en anglais (+0.1 environ).
Si la traduction échoue, on cherche avec la question d'origine : le chat marche quand même.
"""
from core import llm

MODEL = "qwen/qwen3.7-flash"
PROMPT = ("Translate the user's search question into English. Keep technical terms and proper "
          "names unchanged. If it is already in English, repeat it as is. "
          "Reply with the translation only, nothing else.")


def to_english(question):
    """Renvoie (question en anglais, coût en $). En cas de problème : (question d'origine, 0.0)."""
    try:
        text, cost = llm.ask(MODEL, [{"role": "system", "content": PROMPT},
                                     {"role": "user", "content": question}], max_tokens=80)
    except Exception:  # clé absente, réseau, LLMError... : on ne bloque jamais le chat
        return question, 0.0
    text = text.strip().strip('"').strip()
    # Une traduction longue ou sur plusieurs lignes : le modèle a répondu au lieu de traduire
    if not text or "\n" in text or len(text) > 3 * len(question) + 50:
        return question, cost
    return text, cost
