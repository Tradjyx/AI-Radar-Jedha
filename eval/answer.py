"""Règles vérifiables sur la réponse du chat. La fonction reçoit le texte de la réponse et des ids,
sans accès à la base."""
from rag.answer import NO_SOURCE, cited_numbers

MAX_WORDS = 100  # la consigne du chat (rag/answer_prompt.txt) demande 100 mots au plus


def answer_checks(question, text, cited_ids, n_sources):
    """Règles vérifiables d'une réponse, selon le type de question."""

    checks = {}

    # Longueur : 100 mots au plus
    checks["words"] = len(text.split())
    checks["short_enough"] = checks["words"] <= MAX_WORDS

    # Citations : chaque numéro [n] désigne une des sources données à Qwen (de 1 à n_sources)
    checks["citations_valid"] = True
    for number in cited_numbers(text):
        if number < 1 or number > n_sources:
            checks["citations_valid"] = False

    # Dans le sujet : au moins un article attendu figure parmi les sources citées
    if question["type"] == "dans_le_sujet":
        checks["expected_cited"] = False
        for article_id in cited_ids:
            if article_id in question["expected_ids"]:
                checks["expected_cited"] = True

    # Hors sujet : la réponse fixe, sans appel à Qwen
    if question["type"] == "hors_sujet":
        checks["no_source"] = text == NO_SOURCE

    return checks
