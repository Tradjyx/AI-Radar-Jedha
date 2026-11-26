
from rag.retrieval import retrieve_articles


def build_context(articles):
    """Construit le contexte destiné au LLM."""

    if not articles:
        return "Aucun article suffisamment pertinent trouvé."

    context = []

    for i, article in enumerate(articles, start=1):
        text = (
            f"Source {i}\n"
            f"Titre : {article['title']}\n"
            f"Date : {article['published_at']}\n"
            f"Résumé : {article['abstract']}\n"
            f"URL : {article['url']}\n"
        )

        context.append(text)

    return "\n\n".join(context)


def get_context(question, limit=20, min_similarity=0.5, days=None):
    """Recherche les articles et prépare le contexte."""

    articles = retrieve_articles(
        question,
        limit=limit,
        min_similarity=min_similarity,
        days=days
    )

    return build_context(articles)


if __name__ == "__main__":
    question = input("Pose ta question : ")

    context = get_context(question, days=7)

    print(context)

