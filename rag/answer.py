"""Réponse du radar à une question : on cherche les articles les plus proches (rag/retrieval.py),
puis Qwen répond d'après leurs abstracts seulement, en citant ses sources [1], [2]…

    python -m rag.answer "Comment donner une mémoire à long terme à un agent ?"
"""
import re
import sys
from pathlib import Path

from core import llm
from rag.context import build_context
from rag.retrieval import retrieve_articles

MODEL = "qwen/qwen3.7-flash"
PROMPT = Path(__file__).with_name("answer_prompt.txt").read_text()
# Choisis avec une grille de 10 questions : les articles utiles sont au-dessus de 0,45,
# les questions hors sujet (football, MCP) restent en dessous de 0,42. 8 sources : l'article
# attendu n'est pas toujours dans les 5 premiers ; Qwen ne cite ensuite que les utiles.
LIMIT, MIN_SIMILARITY = 8, 0.45
NO_SOURCE = "Le radar n'a pas d'article sur ce sujet."


def cited_numbers(text):
    """Numéros des sources citées dans la réponse : [1], [2, 3], [4; 5], [6-8]…"""
    numbers = set()
    for group in re.findall(r"\[([\d\s,;–-]+)\]", text):
        for first, last in re.findall(r"(\d+)(?:\s*[–-]\s*(\d+))?", group):
            numbers.update(range(int(first), int(last or first) + 1))
    return numbers


def answer(question, limit=LIMIT, min_similarity=MIN_SIMILARITY, max_id=None):
    """Renvoie {answer, sources, cost}. Sans article assez proche, Qwen n'est pas appelé.

    Qwen lit les abstracts (build_context), jamais les fiches françaises, qui résument trop
    et contiennent parfois des erreurs. Les fiches servent seulement à afficher les sources."""
    articles = retrieve_articles(question, limit=limit, min_similarity=min_similarity, max_id=max_id)
    if not articles:
        return {"answer": NO_SOURCE, "sources": [], "cost": 0.0}
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": f"{build_context(articles)}\n\nQuestion : {question}"}]
    text, cost = llm.ask(MODEL, messages, max_tokens=400)
    cited = cited_numbers(text)  # on n'affiche que les sources utilisées dans la réponse
    sources = [{"n": n, "id": a["id"], "title": a["title"], "url": a["url"],
                "published_at": a["published_at"], "summary": a["summary"],
                "abstract": a["abstract"], "similarity": round(a["similarity"], 3)}
               for n, a in enumerate(articles, start=1) if n in cited]
    return {"answer": text.strip(), "sources": sources, "cost": cost}


if __name__ == "__main__":
    result = answer(" ".join(sys.argv[1:]) or input("Pose ta question : "))
    print(result["answer"], "\n")
    for s in result["sources"]:
        print(f"[{s['n']}] ({s['similarity']}) {s['title']}\n    {s['url']}")
    print(f"\nCoût : {result['cost']:.5f} $")
