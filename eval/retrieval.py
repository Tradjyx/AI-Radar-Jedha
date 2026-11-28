"""Métriques de recherche : les articles attendus sont-ils parmi les sources trouvées ?

Les fonctions reçoivent des listes d'ids, sans accès à la base.
"""


def first_rank(expected_ids, found_ids):
    """Rang (1, 2, 3…) du premier article attendu parmi les sources trouvées, ou None."""

    for rank, article_id in enumerate(found_ids, start=1):
        if article_id in expected_ids:
            return rank

    return None


def retrieval_scores(question, found_ids):
    """Métriques de recherche d'une question, selon son type."""

    # Dans le sujet : l'article attendu est-il trouvé, et à quel rang ?
    if question["type"] == "dans_le_sujet":
        rank = first_rank(question["expected_ids"], found_ids)
        if rank is None:
            return {"found": False, "rank": None, "reciprocal_rank": 0.0}
        return {"found": True, "rank": rank, "reciprocal_rank": 1 / rank}

    # Hors sujet : aucune source ne doit passer le seuil
    if question["type"] == "hors_sujet":
        return {"blocked": len(found_ids) == 0}

    # Limite (de l'IA, mais absente du radar) : le nombre de sources, à titre d'information
    return {"n_sources": len(found_ids)}
